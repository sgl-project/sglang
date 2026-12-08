import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.dllm.algorithm.nemotron_fast_diffuser import NemotronFastDiffuser
from sglang.srt.dllm.algorithm.nemotron_linear_spec import NemotronLinearSpec
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, override_platform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _measure_visible_output_ids_peak_bytes(num_tokens: int = 8192) -> tuple[int, int]:
    import tracemalloc
    from array import array

    from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.session.session_controller import Session

    session = Session(num_tokens * 2, session_id="hist-full-completed")
    tok = TokenizedGenerateReqInput(
        rid="t0-full-completed",
        input_text="",
        input_ids=array("q", [1, 2, 3]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=num_tokens),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=SessionParams(id=session.session_id),
    )
    req = session.create_req(tok, tokenizer=None, vocab_size=512)
    req.output_ids = array("q", range(num_tokens))
    req.finished_len = num_tokens
    itemsize = req.output_ids.itemsize
    tracemalloc.start()
    try:
        before_bytes, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        visible_tail = Session._visible_output_ids(req)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(visible_tail) == num_tokens
    return peak_bytes - before_bytes, itemsize


class TestNemotronFastDiffuser(CustomTestCase):
    def test_inherited_errors_name_the_selected_algorithm(self):
        """Invalid options must name the selected algorithm, not its base class."""
        with patch(
            "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.get_platform",
            return_value=SimpleNamespace(is_cuda=True, is_hip=False, is_sail=False),
        ):
            for algorithm in (NemotronFastDiffuser, NemotronLinearSpec):
                with self.subTest(algorithm=algorithm.__name__):
                    args = self._launch_args()
                    args._model_config = SimpleNamespace(quantization=None)
                    algorithm.configure_server_args(args)
                    args.enable_lora = True
                    with self.assertRaisesRegex(
                        ValueError,
                        f"^{algorithm.__name__} does not support LoRA or quantized weights$",
                    ):
                        algorithm.configure_server_args(args)

                    config = DllmConfig(
                        algorithm=algorithm.__name__,
                        algorithm_config={},
                        block_size=4,
                        mask_id=0,
                        max_running_requests=1,
                        first_done_first_out_mode=True,
                    )
                    algorithm(config)
                    config.algorithm_config = {"unknown_option": True}
                    with self.assertRaisesRegex(
                        ValueError, f"^Unknown {algorithm.__name__} options:"
                    ):
                        algorithm(config)

    def _launch_args(self, **overrides):
        return SimpleNamespace(
            **{
                "device": "cuda",
                "base_gpu_id": 0,
                "gpu_id_step": 1,
                "tp_size": 1,
                "dp_size": 1,
                "nnodes": 1,
                "dllm_fdfo": True,
                "pp_size": 1,
                "dcp_size": 1,
                "attn_cp_size": 1,
                "attn_dp_size": 1,
                "ep_join_mode": None,
                "enable_lora": False,
                "_model_config": SimpleNamespace(quantization=None),
                "speculative_algorithm": None,
                "enable_two_batch_overlap": False,
                "enable_strict_thinking": False,
                "enable_streaming_session": False,
                "attention_backend": "flashinfer",
                "prefill_attention_backend": None,
                "decode_attention_backend": None,
                **overrides,
            }
        )

    def _config_args(
        self,
        *,
        vocab_size=512,
        mask_token_id=100,
        dllm_algorithm_config=None,
        max_prefill_tokens=16384,
        context_len=4096,
        max_total_tokens=None,
    ):
        model_config = SimpleNamespace(
            vocab_size=vocab_size,
            context_len=context_len,
            hf_config=SimpleNamespace(
                architectures=["NemotronLabsDiffusionModel"],
                block_size=32,
                mask_token_id=mask_token_id,
            ),
        )
        args = SimpleNamespace(
            dllm_algorithm="NemotronFastDiffuser",
            model_path="dummy",
            revision=None,
            max_running_requests=1,
            max_prefill_tokens=max_prefill_tokens,
            max_total_tokens=max_total_tokens,
            dllm_algorithm_config=dllm_algorithm_config,
            dllm_fdfo=True,
        )
        return model_config, args

    def _request(self, **overrides):
        sampling = SimpleNamespace(
            top_k=1,
            frequency_penalty=0,
            presence_penalty=0,
            repetition_penalty=1,
            min_new_tokens=0,
            min_p=0,
            logit_bias=None,
            json_schema=None,
            regex=None,
            ebnf=None,
            structural_tag=None,
        )
        return SimpleNamespace(
            **{
                "sampling_params": sampling,
                "custom_logit_processor": None,
                "return_logprob": False,
                "return_sampling_mask": False,
                "return_hidden_states": False,
                "grammar": None,
                "token_indices_to_pool": None,
                "multi_item_delimiter_indices": None,
                "session": None,
                **overrides,
            }
        )

    def test_config_rejects_invalid_mask_token_id_and_block_size(self):
        model_config, args = self._config_args(vocab_size=1, mask_token_id=0)
        with patch(
            "sglang.srt.dllm.config.ModelConfig.from_server_args",
            return_value=model_config,
        ):
            with self.assertRaisesRegex(ValueError, "non-mask token"):
                DllmConfig.from_server_args(args)
        for mask_token_id, valid in (
            (-1, False),
            (512, False),
            (True, False),
            (None, False),
            (0, True),
            (511, True),
        ):
            with self.subTest(mask_token_id=mask_token_id):
                model_config, args = self._config_args(mask_token_id=mask_token_id)
                with patch(
                    "sglang.srt.dllm.config.ModelConfig.from_server_args",
                    return_value=model_config,
                ):
                    if valid:
                        config = DllmConfig.from_server_args(args)
                        self.assertEqual(config.mask_id, mask_token_id)
                    else:
                        with self.assertRaisesRegex(ValueError, "mask_token_id"):
                            DllmConfig.from_server_args(args)
        for (
            yaml_text,
            max_prefill_tokens,
            context_len,
            max_total_tokens,
            expected,
            err_pattern,
        ) in (
            ("", 16384, 4096, None, 32, None),
            ("false\n", 16384, 4096, None, None, "YAML mapping"),
            ("0\n", 16384, 4096, None, None, "YAML mapping"),
            ("[]\n", 16384, 4096, None, None, "YAML mapping"),
            ('""\n', 16384, 4096, None, None, "YAML mapping"),
            ('block_size: "32"\n', 16384, 4096, None, None, "block_size"),
            ("block_size: null\n", 16384, 4096, None, None, "block_size"),
            ("block_size: true\n", 16384, 4096, None, None, "block_size"),
            ("block_size: 1\n", 16384, 4096, None, None, "block_size"),
            ("block_size: 33\n", 32, 4096, None, None, "max_prefill_tokens"),
            ("block_size: 32\n", 31, 4096, None, None, "max_prefill_tokens"),
            ("block_size: 32\n", 16384, 32, 1024, None, "context_len"),
            ("block_size: 32\n", 16384, 39, 1024, None, "context_len"),
            ("block_size: 32\n", 16384, 64, 32, None, "max_total_tokens"),
            ("block_size: 32\n", 16384, 64, 39, None, "max_total_tokens"),
            ("block_size: 32\n", 32, 40, 40, 32, None),
            ("block_size: 2\n", 16384, 4096, None, 2, None),
            ("threshold: 0.9\n", 16384, 4096, None, 32, None),
            (
                "threshold: 2\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                f"threshold: {10**400}\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                "threshold: true\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                "threshold: .nan\n",
                16384,
                4096,
                None,
                None,
                "threshold must be between 0 and 1",
            ),
            (
                "3: 1\nextra: 2\n",
                16384,
                4096,
                None,
                None,
                "Unknown NemotronFastDiffuser options",
            ),
        ):
            with (
                self.subTest(
                    yaml_text=yaml_text.strip(),
                    max_prefill_tokens=max_prefill_tokens,
                    context_len=context_len,
                    max_total_tokens=max_total_tokens,
                ),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                cfg_path = Path(tmpdir) / "algo.yaml"
                cfg_path.write_text(yaml_text)
                model_config, args = self._config_args(
                    dllm_algorithm_config=str(cfg_path),
                    max_prefill_tokens=max_prefill_tokens,
                    context_len=context_len,
                    max_total_tokens=max_total_tokens,
                )
                with patch(
                    "sglang.srt.dllm.config.ModelConfig.from_server_args",
                    return_value=model_config,
                ):
                    if expected is not None:
                        config = DllmConfig.from_server_args(args)
                        self.assertEqual(config.block_size, expected)
                    else:
                        with self.assertRaisesRegex(ValueError, err_pattern):
                            DllmConfig.from_server_args(args)
        nemotron_cfg = DllmConfig(
            algorithm="NemotronFastDiffuser",
            algorithm_config={},
            block_size=32,
            mask_id=100,
            max_running_requests=1,
            first_done_first_out_mode=True,
            requires_separate_context_encoding=True,
        )
        other_dllm_cfg = DllmConfig(
            algorithm="LowConfidence",
            algorithm_config={},
            block_size=32,
            mask_id=100,
            max_running_requests=1,
            first_done_first_out_mode=False,
            requires_separate_context_encoding=False,
        )
        for dllm_cfg, max_req_len, max_req_input_len, should_pass in (
            (nemotron_cfg, 31, -6, False),
            (nemotron_cfg, 38, 1, False),
            (nemotron_cfg, 39, 2, True),
            (other_dllm_cfg, 38, 1, True),
            (None, 31, 1, True),
        ):
            with self.subTest(
                algorithm=None if dllm_cfg is None else dllm_cfg.algorithm,
                max_req_input_len=max_req_input_len,
            ):
                sched = SimpleNamespace(
                    server_args=SimpleNamespace(),
                    max_req_len=max_req_len,
                    max_req_input_len=max_req_input_len,
                    _abort_dllm_req=lambda req: None,
                )
                with (
                    patch(
                        "sglang.srt.dllm.mixin.scheduler.get_exec",
                        return_value=SimpleNamespace(
                            dllm=SimpleNamespace(
                                dllm_algorithm=(
                                    None if dllm_cfg is None else dllm_cfg.algorithm
                                )
                            )
                        ),
                    ),
                    patch(
                        "sglang.srt.dllm.mixin.scheduler.DllmConfig.from_server_args",
                        return_value=dllm_cfg,
                    ),
                ):
                    if should_pass:
                        SchedulerDllmMixin.init_diffusion_llm(sched)
                        self.assertIs(sched.dllm_config, dllm_cfg)
                    else:
                        with self.assertRaisesRegex(ValueError, "prompt headroom"):
                            SchedulerDllmMixin.init_diffusion_llm(sched)
        for bad_mask_id in (-1, True):
            with self.subTest(direct_mask_id=bad_mask_id):
                with self.assertRaisesRegex(ValueError, "mask_id"):
                    NemotronFastDiffuser(
                        DllmConfig(
                            algorithm="NemotronFastDiffuser",
                            algorithm_config={},
                            block_size=4,
                            mask_id=bad_mask_id,
                            max_running_requests=1,
                            first_done_first_out_mode=True,
                            requires_separate_context_encoding=True,
                        )
                    )
        for bad_opts, err_pattern in (
            ({"threshold": 10**400}, "threshold must be between 0 and 1"),
            ({3: 1, "extra": 2}, "Unknown NemotronFastDiffuser options"),
        ):
            with self.subTest(bad_opts=repr(bad_opts)):
                with self.assertRaisesRegex(ValueError, err_pattern):
                    NemotronFastDiffuser(
                        DllmConfig(
                            algorithm="NemotronFastDiffuser",
                            algorithm_config=bad_opts,
                            block_size=4,
                            mask_id=0,
                            max_running_requests=1,
                            first_done_first_out_mode=True,
                            requires_separate_context_encoding=True,
                        )
                    )

    def test_launch_rejects_attention_dp(self):
        with (
            override_platform(is_cuda=True, is_hip=False, is_sail=False, device_sm=90),
            self.assertRaisesRegex(ValueError, "attention DP"),
        ):
            NemotronFastDiffuser.configure_server_args(
                self._launch_args(attn_dp_size=2)
            )

    def test_strict_thinking_and_attached_grammar_are_rejected(self):
        with (
            override_platform(is_cuda=True, is_hip=False, is_sail=False, device_sm=90),
            self.assertRaisesRegex(ValueError, "enable-strict-thinking"),
        ):
            NemotronFastDiffuser.configure_server_args(
                self._launch_args(enable_strict_thinking=True)
            )
        flagged_args = self._launch_args(enable_streaming_session=True)
        with override_platform(is_cuda=True, is_hip=False, is_sail=False, device_sm=90):
            NemotronFastDiffuser.configure_server_args(flagged_args)
        self.assertTrue(resolving_view(flagged_args).disable_radix_cache)
        import asyncio

        from sglang.srt.managers.io_struct import (
            OpenSessionReqInput,
            OpenSessionReqOutput,
        )
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        fake_tm = SimpleNamespace(auto_create_handle_loop=lambda: None)
        for algo_name, flag_enabled, expected_re, forbidden_sub in (
            (
                "NemotronFastDiffuser",
                False,
                "ordinary session",
                "--enable-streaming-session",
            ),
            (
                "NemotronFastDiffuser",
                True,
                "ordinary session",
                "--enable-streaming-session",
            ),
            (None, False, "--enable-streaming-session", "NemotronFastDiffuser"),
        ):
            with (
                self.subTest(open_session_algo=algo_name, flag_enabled=flag_enabled),
                patch(
                    "sglang.srt.managers.tokenizer_control_mixin.get_exec",
                    return_value=SimpleNamespace(
                        dllm=SimpleNamespace(dllm_algorithm=algo_name)
                    ),
                ),
                patch(
                    "sglang.srt.managers.tokenizer_control_mixin.get_serving",
                    return_value=SimpleNamespace(enable_streaming_session=flag_enabled),
                ),
                self.assertRaisesRegex(ValueError, expected_re) as exc_ctx,
            ):
                asyncio.run(
                    TokenizerControlMixin.open_session(
                        fake_tm,
                        OpenSessionReqInput(capacity_of_str_len=128, streaming=True),
                    )
                )
            self.assertNotIn(forbidden_sub, str(exc_ctx.exception))
        opened_calls = []

        def _fake_open(req):
            opened_calls.append(req)
            return OpenSessionReqOutput(session_id=req.session_id, success=True)

        fake_sched = SimpleNamespace(
            session_controller=SimpleNamespace(open=_fake_open),
            enable_session_radix_cache=False,
        )
        with (
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(
                    dllm=SimpleNamespace(dllm_algorithm="NemotronFastDiffuser")
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(pp_rank=0, tp_rank=0, attn_cp_rank=0),
            ),
        ):
            sched_out = Scheduler.open_session(
                fake_sched,
                OpenSessionReqInput(
                    capacity_of_str_len=128, session_id="s-stream", streaming=True
                ),
            )
        self.assertFalse(sched_out.success)
        self.assertEqual(opened_calls, [])
        self.assertIsNone(NemotronFastDiffuser.validate_request(self._request()))
        for field, value in (
            ("grammar", object()),
            ("token_indices_to_pool", [0]),
            ("multi_item_delimiter_indices", [1]),
        ):
            with self.subTest(field=field):
                self.assertIsNotNone(
                    NemotronFastDiffuser.validate_request(
                        self._request(**{field: value})
                    )
                )
        from array import array

        import msgspec

        from sglang.srt.dllm.mixin.req import DllmReqPhase
        from sglang.srt.managers.io_struct import (
            SessionParams,
            TokenizedGenerateReqInput,
        )
        from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.session.session_controller import Session

        dllm_cfg = DllmConfig(
            algorithm="NemotronFastDiffuser",
            algorithm_config={},
            block_size=4,
            mask_id=3,
            max_running_requests=1,
            first_done_first_out_mode=True,
            requires_separate_context_encoding=True,
        )
        for field, value in (
            (None, None),
            ("token_indices_to_pool", [0]),
            ("multi_item_delimiter_indices", [1]),
        ):
            with self.subTest(session_field=field), get_parallel().override(tp_rank=0):
                kwargs = {field: value} if field is not None else {}
                tok_req = TokenizedGenerateReqInput(
                    rid=f"session-{field or 'default'}",
                    input_text="",
                    input_ids=array("q", [1, 2, 3]),
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=SamplingParams(temperature=0.0, max_new_tokens=0),
                    return_logprob=False,
                    logprob_start_len=-1,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                    session_params=SessionParams(id="s1"),
                    **kwargs,
                )
                session = Session(128, session_id="s1")
                session_req = session.create_req(
                    tok_req, tokenizer=None, vocab_size=512, dllm_config=dllm_cfg
                )
                self.assertIs(session_req.dllm_config, dllm_cfg)
                self.assertEqual(session_req.dllm_phase, DllmReqPhase.INCOMING_PREFILL)
                self.assertEqual(
                    isinstance(session_req.to_finish, FINISH_ABORT),
                    field is not None,
                )
                self.assertEqual(len(session.turns), 0 if field is not None else 1)
                if field is not None:
                    ar_session = Session(128, session_id="s-ar")
                    ar_req = ar_session.create_req(
                        tok_req, tokenizer=None, vocab_size=512, dllm_config=None
                    )
                    self.assertIsInstance(ar_req.to_finish, FINISH_ABORT)
                    self.assertIn("sessions", ar_req.to_finish.message)
                    self.assertEqual(len(ar_session.turns), 0)
                if field is None:
                    session_req.finished_reason = FINISH_ABORT("done")
                    append_tok = msgspec.structs.replace(
                        tok_req,
                        rid="session-append-pool",
                        input_ids=array("q", [4, 5]),
                        session_params=SessionParams(id="s1", rid=session_req.rid),
                        token_indices_to_pool=[0],
                    )
                    append_req = session.create_req(
                        append_tok,
                        tokenizer=None,
                        vocab_size=512,
                        dllm_config=dllm_cfg,
                    )
                    self.assertIsInstance(append_req.to_finish, FINISH_ABORT)
                    self.assertEqual(len(session.turns), 1)
                    for suffix, bad_kwargs in (
                        (
                            "penalty",
                            {
                                "sampling_params": SamplingParams(
                                    temperature=0.0,
                                    frequency_penalty=0.5,
                                    max_new_tokens=4,
                                )
                            },
                        ),
                        ("logprob", {"return_logprob": True}),
                        ("hidden", {"return_hidden_states": True}),
                        (
                            "schema",
                            {
                                "sampling_params": SamplingParams(
                                    temperature=0.0,
                                    max_new_tokens=4,
                                    json_schema='{"type":"object"}',
                                )
                            },
                        ),
                    ):
                        bad_rid = f"session-bad-{suffix}"
                        bad_tok = msgspec.structs.replace(
                            tok_req,
                            rid=bad_rid,
                            input_ids=[6, 7, 8],
                            session_params=SessionParams(id="s1"),
                            **bad_kwargs,
                        )
                        bad_req = session.create_req(
                            bad_tok,
                            tokenizer=None,
                            vocab_size=512,
                            dllm_config=dllm_cfg,
                        )
                        self.assertIsInstance(bad_req.to_finish, FINISH_ABORT)
                        self.assertIn(
                            "NemotronFastDiffuser supports greedy decoding",
                            bad_req.to_finish.message,
                        )
                        self.assertNotIn(bad_rid, session.turns)
                        self.assertEqual(len(session.turns), 1)
                        child_req = session.create_req(
                            msgspec.structs.replace(
                                tok_req,
                                rid=f"session-child-{suffix}",
                                input_ids=[9],
                                session_params=SessionParams(id="s1", rid=bad_rid),
                            ),
                            tokenizer=None,
                            vocab_size=512,
                            dllm_config=dllm_cfg,
                        )
                        self.assertIsInstance(child_req.to_finish, FINISH_ABORT)
                        self.assertIn(
                            "Invalid request session id", child_req.to_finish.message
                        )
                        self.assertEqual(len(session.turns), 1)
                    from contextlib import ExitStack

                    from sglang.srt.disaggregation.mode import DisaggregationMode
                    from sglang.srt.managers.req import Req
                    from sglang.srt.managers.scheduler_components.request_retirer import (
                        RequestRetirer,
                    )
                    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

                    aborted = []
                    queued = []
                    sched_session = Session(128, session_id="s-sched")
                    noop = lambda *_a, **_kw: None

                    def _make_retirer(on_abort):
                        return RequestRetirer(
                            tree_cache=SimpleNamespace(finish=noop),
                            beam_coordinator=SimpleNamespace(retire_group=noop),
                            hisparse_coordinator=None,
                            uocr_runtime=None,
                            sampling_params_pool=SimpleNamespace(release=noop),
                            send_abort_output=on_abort,
                            stream_output=noop,
                        )

                    sched_stub = SimpleNamespace(
                        enable_session_radix_cache=False,
                        session_controller={"s-sched": sched_session},
                        tokenizer=None,
                        model_config=SimpleNamespace(
                            vocab_size=512,
                            token_id_vocab_size=512,
                            hf_eos_token_id=None,
                        ),
                        disaggregation_mode=DisaggregationMode.NULL,
                        _create_generation_req=lambda _recv, *a, **kw: Req(*a, **kw),
                        dllm_config=dllm_cfg,
                        metrics_reporter=SimpleNamespace(enable_metrics=False),
                        init_req_max_new_tokens=noop,
                        _add_request_to_queue=queued.append,
                        _maybe_namespace_elastic_radix_cache=noop,
                        _record_kv_event_lora_name=noop,
                        validate_dllm_request=lambda r: dllm_cfg.validate_request(r),
                        spec_algorithm=SpeculativeAlgorithm.from_string(None),
                        draft_worker=None,
                        uocr_runtime=None,
                        _embedding_preserve_last_token_id=False,
                        _lacks_decode_peer=lambda _r: False,
                        _validate_bidir_prompt_cut=lambda _r: None,
                        enable_overlap=False,
                        max_req_input_len=8,
                        _bind_pp_arrival_prefetch=noop,
                        _can_batch_linker_ingress_request=lambda _r: False,
                        _flush_linker_ingress_batch=noop,
                        _uses_pp_linker_boundary=lambda: False,
                        invariant_checker=SimpleNamespace(expect_output=noop),
                        grammar_manager=SimpleNamespace(
                            process_req_with_grammar=lambda _r: False
                        ),
                        request_retirer=_make_retirer(
                            lambda msg, r: aborted.append((r, msg))
                        ),
                    )
                    sched_stub._finish_generate_request = lambda r: (
                        Scheduler._finish_generate_request(sched_stub, r)
                    )
                    with (
                        patch(
                            "sglang.srt.managers.scheduler.get_serving",
                            return_value=SimpleNamespace(allow_auto_truncate=False),
                        ),
                        patch(
                            "sglang.srt.managers.scheduler.get_device",
                            return_value=SimpleNamespace(mlx_enable_sampling=False),
                        ),
                        patch(
                            "sglang.srt.managers.req.get_spec",
                            return_value=SimpleNamespace(speculative_algorithm=None),
                        ),
                        patch(
                            "sglang.srt.managers.utils.get_serving",
                            return_value=SimpleNamespace(weight_version=None),
                        ),
                    ):
                        for bad_rid, bad_kwargs in (
                            (
                                "sched-bad-pen",
                                {
                                    "sampling_params": SamplingParams(
                                        temperature=0.0,
                                        frequency_penalty=0.5,
                                        max_new_tokens=4,
                                    )
                                },
                            ),
                            ("sched-bad-lp", {"return_logprob": True}),
                        ):
                            prev_aborted = len(aborted)
                            with ExitStack() as stack:
                                Scheduler._handle_generate_request(
                                    sched_stub,
                                    msgspec.structs.replace(
                                        tok_req,
                                        rid=bad_rid,
                                        input_ids=[6, 7],
                                        bootstrap_port=0,
                                        session_params=SessionParams(id="s-sched"),
                                        **bad_kwargs,
                                    ),
                                    stack,
                                )
                            self.assertNotIn(bad_rid, sched_session.turns)
                            self.assertEqual(queued, [])
                            self.assertEqual(len(aborted), prev_aborted + 1)
                            self.assertEqual(
                                aborted[-1][1].finished_reason["status_code"], 400
                            )
                            prev_aborted = len(aborted)
                            with ExitStack() as stack:
                                Scheduler._handle_generate_request(
                                    sched_stub,
                                    msgspec.structs.replace(
                                        tok_req,
                                        rid=f"{bad_rid}-child",
                                        input_ids=[8],
                                        bootstrap_port=0,
                                        session_params=SessionParams(
                                            id="s-sched", rid=bad_rid
                                        ),
                                    ),
                                    stack,
                                )
                            self.assertEqual(queued, [])
                            self.assertEqual(len(aborted), prev_aborted + 1)
                            self.assertIn(
                                "Invalid request session id",
                                aborted[-1][1].finished_reason["message"],
                            )

                        with ExitStack() as stack:
                            Scheduler._handle_generate_request(
                                sched_stub,
                                msgspec.structs.replace(
                                    tok_req,
                                    rid="sched-valid-first",
                                    input_ids=array("q", [1, 2, 3, 4, 5]),
                                    bootstrap_port=0,
                                    session_params=SessionParams(id="s-sched"),
                                ),
                                stack,
                            )
                        first_req = queued.pop()
                        first_req.finish_outside_step(FINISH_LENGTH(1))
                        for bad_rid, bad_ids, bad_extra in (
                            (
                                "sched-overlong",
                                array("q", [6, 7, 8, 9, 10]),
                                {},
                            ),
                            (
                                "sched-bad-experts",
                                array("q", [6]),
                                {
                                    "return_routed_experts": True,
                                    "routed_experts_start_len": 99,
                                },
                            ),
                        ):
                            with ExitStack() as stack:
                                Scheduler._handle_generate_request(
                                    sched_stub,
                                    msgspec.structs.replace(
                                        tok_req,
                                        rid=bad_rid,
                                        input_ids=bad_ids,
                                        bootstrap_port=0,
                                        session_params=SessionParams(
                                            id="s-sched", rid="sched-valid-first"
                                        ),
                                        **bad_extra,
                                    ),
                                    stack,
                                )
                            refused_req = queued.pop()
                            self.assertIsInstance(refused_req.to_finish, FINISH_ABORT)
                            self.assertNotIn(bad_rid, sched_session.turns)
                            prev_aborted = len(aborted)
                            with ExitStack() as stack:
                                Scheduler._handle_generate_request(
                                    sched_stub,
                                    msgspec.structs.replace(
                                        tok_req,
                                        rid=f"{bad_rid}-child",
                                        input_ids=array("q", [11]),
                                        bootstrap_port=0,
                                        session_params=SessionParams(
                                            id="s-sched", rid=bad_rid
                                        ),
                                    ),
                                    stack,
                                )
                            self.assertEqual(queued, [])
                            self.assertEqual(len(aborted), prev_aborted + 1)
                            self.assertIn(
                                "Invalid request session id",
                                aborted[-1][1].finished_reason["message"],
                            )

                        queue_sched = SimpleNamespace(
                            **{
                                **sched_stub.__dict__,
                                "enable_priority_scheduling": False,
                                "abort_on_priority_when_disabled": False,
                                "max_queued_requests": 1,
                                "waiting_queue": [SimpleNamespace(rid="occupying")],
                            }
                        )
                        queue_sched._set_or_validate_priority = lambda r: (
                            Scheduler._set_or_validate_priority(queue_sched, r)
                        )
                        queue_sched._abort_on_queued_limit = lambda r: (
                            Scheduler._abort_on_queued_limit(queue_sched, r)
                        )
                        queue_sched._finish_generate_request = lambda r: (
                            Scheduler._finish_generate_request(queue_sched, r)
                        )
                        queue_sched._abort_unavailable = lambda r, *, message: (
                            Scheduler._abort_unavailable(
                                queue_sched, r, message=message
                            )
                        )
                        queue_sched._add_request_to_queue = (
                            lambda r, is_retracted=False: (
                                Scheduler._add_request_to_queue(
                                    queue_sched, r, is_retracted=is_retracted
                                )
                            )
                        )
                        prev_aborted = len(aborted)
                        with ExitStack() as stack:
                            Scheduler._handle_generate_request(
                                queue_sched,
                                msgspec.structs.replace(
                                    tok_req,
                                    rid="sched-queue-full",
                                    input_ids=array("q", [11]),
                                    bootstrap_port=0,
                                    session_params=SessionParams(
                                        id="s-sched", rid="sched-valid-first"
                                    ),
                                ),
                                stack,
                            )
                        self.assertEqual(len(aborted), prev_aborted + 1)
                        self.assertEqual(
                            aborted[-1][1].finished_reason["status_code"], 503
                        )
                        self.assertNotIn("sched-queue-full", sched_session.turns)
                        prev_aborted = len(aborted)
                        with ExitStack() as stack:
                            Scheduler._handle_generate_request(
                                sched_stub,
                                msgspec.structs.replace(
                                    tok_req,
                                    rid="sched-queue-full-child",
                                    input_ids=array("q", [12]),
                                    bootstrap_port=0,
                                    session_params=SessionParams(
                                        id="s-sched", rid="sched-queue-full"
                                    ),
                                ),
                                stack,
                            )
                        self.assertEqual(queued, [])
                        self.assertEqual(len(aborted), prev_aborted + 1)
                        self.assertIn(
                            "Invalid request session id",
                            aborted[-1][1].finished_reason["message"],
                        )

                        with ExitStack() as stack:
                            Scheduler._handle_generate_request(
                                sched_stub,
                                msgspec.structs.replace(
                                    tok_req,
                                    rid="sched-valid-child",
                                    input_ids=array("q", [11]),
                                    bootstrap_port=0,
                                    session_params=SessionParams(
                                        id="s-sched", rid="sched-valid-first"
                                    ),
                                ),
                                stack,
                            )
                        self.assertEqual([r.rid for r in queued], ["sched-valid-child"])
                        queued.clear()

                        stream_session = Session(
                            128, session_id="s-stream-lc", streaming=True
                        )
                        lc_cfg = DllmConfig(
                            algorithm="LowConfidence",
                            algorithm_config={},
                            block_size=4,
                            mask_id=3,
                            max_running_requests=4,
                        )
                        lc_aborted = []
                        lc_queued = []
                        lc_retirer = _make_retirer(lambda _m, r: lc_aborted.append(r))
                        lc_sched = SimpleNamespace(
                            **{
                                **sched_stub.__dict__,
                                "session_controller": {"s-stream-lc": stream_session},
                                "dllm_config": lc_cfg,
                                "_add_request_to_queue": lc_queued.append,
                                "validate_dllm_request": lc_cfg.validate_request,
                                "request_retirer": lc_retirer,
                            }
                        )
                        lc_sched._finish_generate_request = lambda r: (
                            Scheduler._finish_generate_request(lc_sched, r)
                        )
                        for lc_rid in ("lc-a", "lc-b", "lc-c"):
                            with ExitStack() as stack:
                                Scheduler._handle_generate_request(
                                    lc_sched,
                                    msgspec.structs.replace(
                                        tok_req,
                                        rid=lc_rid,
                                        input_ids=array("q", [1, 2]),
                                        bootstrap_port=0,
                                        session_params=SessionParams(id="s-stream-lc"),
                                    ),
                                    stack,
                                )
                        self.assertTrue(stream_session._inflight)
                        self.assertEqual([r.rid for r in lc_queued], ["lc-a"])
                        self.assertEqual([r.rid for r in lc_aborted], ["lc-b", "lc-c"])
                        self.assertIsNone(lc_aborted[0].session)
                        self.assertIn(
                            "active request", lc_aborted[1].finished_reason.message
                        )

                        orig_create = sched_session.create_req

                        def _late_grammar(*a, **kw):
                            r = orig_create(*a, **kw)
                            r.grammar = object()
                            return r

                        sched_session.create_req = _late_grammar
                        prev_aborted = len(aborted)
                        with ExitStack() as stack:
                            Scheduler._handle_generate_request(
                                sched_stub,
                                msgspec.structs.replace(
                                    tok_req,
                                    rid="sched-late-grammar",
                                    input_ids=[6, 7],
                                    bootstrap_port=0,
                                    session_params=SessionParams(id="s-sched"),
                                ),
                                stack,
                            )
                        self.assertNotIn("sched-late-grammar", sched_session.turns)
                        self.assertEqual(queued, [])
                        self.assertEqual(len(aborted), prev_aborted + 1)
                        self.assertEqual(
                            aborted[-1][1].finished_reason["status_code"], 400
                        )

                    for streaming, finished_len, expected in (
                        (False, 1, [1, 2, 3, 4, 5]),
                        (True, 1, [1, 2, 3, 4, 5]),
                        (False, None, [1, 2, 3, 4, 9, 9, 9, 5]),
                    ):
                        hist_session = Session(
                            128,
                            session_id=f"hist-{streaming}-{finished_len}",
                            streaming=streaming,
                        )
                        turn0_tok = msgspec.structs.replace(
                            tok_req,
                            rid=f"t0-{streaming}-{finished_len}",
                            input_ids=array("q", [1, 2, 3]),
                            sampling_params=SamplingParams(
                                temperature=0.0, max_new_tokens=4
                            ),
                            session_params=SessionParams(id=hist_session.session_id),
                        )
                        r0 = hist_session.create_req(
                            turn0_tok,
                            tokenizer=None,
                            vocab_size=512,
                            dllm_config=dllm_cfg,
                        )
                        r0.output_ids = array("q", [4, 9, 9, 9])
                        r0.finished_reason = FINISH_ABORT("done")
                        r0.finished_len = finished_len
                        if streaming:
                            hist_session.finish_req(r0)
                        turn1_tok = msgspec.structs.replace(
                            turn0_tok,
                            rid=f"t1-{streaming}-{finished_len}",
                            input_ids=array("q", [5]),
                            session_params=SessionParams(
                                id=hist_session.session_id,
                                rid=None if streaming else r0.rid,
                            ),
                        )
                        r1 = hist_session.create_req(
                            turn1_tok,
                            tokenizer=None,
                            vocab_size=512,
                            dllm_config=dllm_cfg,
                        )
                        self.assertEqual(list(r1.origin_input_ids), expected)
                        self.assertEqual(list(r1.origin_input_ids_unpadded), expected)
                        r1_err = NemotronFastDiffuser.validate_request(r1)
                        self.assertEqual(r1_err is not None, streaming)
                        if streaming:
                            self.assertIn("ordinary session", r1_err)
                            self.assertNotIn("temperature=0", r1_err)
                    import tracemalloc

                    if not tracemalloc.is_tracing():
                        delta_peak, itemsize = _measure_visible_output_ids_peak_bytes()
                    else:
                        import os
                        import subprocess
                        import sys

                        probe_env = os.environ.copy()
                        probe_env.pop("PYTHONTRACEMALLOC", None)
                        probe_env["PYTHONPATH"] = os.pathsep.join(
                            [os.path.dirname(os.path.abspath(__file__)), *sys.path]
                        )
                        mod_name = os.path.splitext(os.path.basename(__file__))[0]
                        out = subprocess.check_output(
                            [
                                sys.executable,
                                "-c",
                                (
                                    f"import {mod_name} as m\n"
                                    "print(*m._measure_visible_output_ids_peak_bytes())"
                                ),
                            ],
                            env=probe_env,
                            text=True,
                        )
                        delta_peak, itemsize = map(
                            int, out.strip().splitlines()[-1].split()
                        )
                    self.assertLess(delta_peak, 2 * 8192 * itemsize)
                from sglang.srt.managers.io_struct import GenerateReqInput

                tok_obj = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    session_params={"id": "s1"},
                    sampling_params={"max_new_tokens": 0},
                    token_indices_to_pool=(
                        value if field == "token_indices_to_pool" else None
                    ),
                    multi_item_delimiter_indices=(
                        value if field == "multi_item_delimiter_indices" else None
                    ),
                )
                if field is not None:
                    with self.assertRaisesRegex(ValueError, "sessions"):
                        TokenizerManager._validate_token_indices_to_pool(
                            None, tok_obj, [1, 2, 3]
                        )
                    for null_sp in (
                        {"id": None},
                        {"id": None, "rid": None},
                    ):
                        tok_obj.session_params = null_sp
                        TokenizerManager._validate_token_indices_to_pool(
                            None, tok_obj, [1, 2, 3]
                        )
                else:
                    TokenizerManager._validate_token_indices_to_pool(
                        None, tok_obj, [1, 2, 3]
                    )
        algo = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={},
                block_size=4,
                mask_id=3,
                max_running_requests=1,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        runner = SimpleNamespace(
            forward=lambda batch, pp_proxy_tensors=None: SimpleNamespace(
                logits_output=LogitsProcessorOutput(next_token_logits=None),
                can_run_graph=False,
            )
        )
        with self.assertRaisesRegex(RuntimeError, "next_token_logits"):
            algo.run(
                runner,
                SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND, input_ids=torch.tensor([1, 2])
                ),
            )

    def test_launch_keeps_graph_choices_and_disables_prefix_caching(self):
        for decode, prefill in (
            (Backend.FULL, Backend.BREAKABLE),
            (Backend.DISABLED, Backend.FULL),
            (Backend.DISABLED, Backend.DISABLED),
        ):
            with (
                self.subTest(decode=decode, prefill=prefill),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, device_sm=90
                ),
            ):
                args = self._launch_args(
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=decode),
                        prefill=PhaseConfig(backend=prefill),
                    ),
                    disable_radix_cache=False,
                    chunked_prefill_size=128,
                )
                NemotronFastDiffuser.configure_server_args(args)
                resolved = resolving_view(args)
                self.assertEqual(resolved.cuda_graph_config.decode.backend, decode)
                self.assertEqual(resolved.cuda_graph_config.prefill.backend, prefill)
                self.assertTrue(resolved.disable_radix_cache)
                self.assertEqual(resolved.chunked_prefill_size, -1)

    def test_requests_for_hidden_states_are_rejected(self):
        for hidden_states in (False, True):
            error = NemotronFastDiffuser.validate_request(
                self._request(return_hidden_states=hidden_states)
            )
            self.assertEqual(error is not None, hidden_states)

    def test_mask_predictions_still_resolve_the_block(self):
        for mask_id, seed_id, best_id, mask_logit, best_logit in (
            (3, 0, 1, 5.0, 1.0),
            (0, 1, 3, 120.0, 2.0),
            (2, 0, 3, 120.0, 2.0),
            (2, 0, 1, 120.0, 2.0),
            (4, 0, 3, 120.0, 2.0),
        ):
            with self.subTest(mask_id=mask_id, best_id=best_id):
                algorithm = NemotronFastDiffuser(
                    DllmConfig(
                        algorithm="NemotronFastDiffuser",
                        algorithm_config={},
                        block_size=4,
                        mask_id=mask_id,
                        max_running_requests=1,
                        first_done_first_out_mode=True,
                        requires_separate_context_encoding=True,
                    )
                )
                batch = SimpleNamespace(
                    input_ids=torch.tensor([seed_id, mask_id, mask_id, mask_id])
                )
                row = torch.zeros(5)
                row[best_id] = best_logit
                row[mask_id] = mask_logit
                logits = row.unsqueeze(0).repeat(4, 1)
                for _ in range(3):
                    done = algorithm.step(batch, logits, [{}])
                self.assertEqual(done, [True])
                self.assertEqual(
                    batch.input_ids.tolist(), [seed_id, best_id, best_id, best_id]
                )

        algorithm = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={},
                block_size=3,
                mask_id=0,
                max_running_requests=1,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        near_tie_logits = torch.full((3, 5), -100.0, dtype=torch.float32)
        near_tie_logits[:, 1] = 0.0
        near_tie_logits[:, 2] = 2**-25
        batch = SimpleNamespace(input_ids=torch.tensor([4, 0, 4]))
        algorithm.step(batch, near_tie_logits, [{}])
        self.assertEqual(batch.input_ids[1].item(), 2)

        batch = SimpleNamespace(input_ids=torch.tensor([2, 0, 0]))
        token_order = torch.tensor(
            [[0.0, 0.0, 10.0], [120.0, 0.0, 2**-20], [120.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        done = algorithm.step(batch, token_order, [{}])
        self.assertEqual(done, [False])
        self.assertEqual(batch.input_ids.tolist(), [2, 2, 0])

        batch = SimpleNamespace(input_ids=torch.tensor([2, 0, 0]))
        pos_order = torch.tensor(
            [[0.0, 0.0, 10.0], [120.0, 0.0, -50.0], [120.0, -50.0, 2**-20]],
            dtype=torch.float32,
        )
        done = algorithm.step(batch, pos_order, [{}])
        self.assertEqual(done, [False])
        self.assertEqual(batch.input_ids.tolist(), [2, 0, 2])

        for threshold, logits, mask_id, seed_id, expected_ids, expected_done in (
            (
                0.0,
                torch.tensor(
                    [[10.0, 0.0, 0.0], [0.0, -200.0, 116.0], [0.0, -200.0, 140.0]],
                    dtype=torch.float32,
                ),
                2,
                1,
                [1, 0, 0],
                [True],
            ),
            (
                1e-50,
                torch.tensor(
                    [[10.0, 0.0, 0.0], [0.0, -200.0, 116.0], [0.0, -200.0, 140.0]],
                    dtype=torch.float32,
                ),
                2,
                1,
                [1, 0, 2],
                [False],
            ),
            (
                5e-324,
                torch.tensor(
                    [[10.0, 0.0, 0.0], [0.0, -200.0, 744.5], [0.0, -200.0, 745.0]],
                    dtype=torch.float32,
                ),
                2,
                1,
                [1, 0, 2],
                [False],
            ),
            (
                0.9,
                torch.tensor(
                    [
                        [25.0, 0.0, -64.0],
                        [25.0, 0.0, -64.0],
                        [2.1972246170043945, 0.0, -64.0],
                    ],
                    dtype=torch.float32,
                ),
                1,
                2,
                [2, 0, 0],
                [True],
            ),
            (
                0.49999999999999994,
                torch.tensor([[0.0, 0.0, -64.0]], dtype=torch.float32).repeat(3, 1),
                1,
                2,
                [2, 0, 0],
                [True],
            ),
            (
                0.1,
                torch.tensor([[0.0] * 10 + [-1000.0]], dtype=torch.float32).repeat(
                    3, 1
                ),
                10,
                1,
                [1, 0, 0],
                [True],
            ),
            (
                1.0,
                torch.tensor(
                    [[-100.0, 100.0, -100.0, -100.0]], dtype=torch.float32
                ).repeat(3, 1),
                0,
                2,
                [2, 1, 1],
                [True],
            ),
            (
                float.fromhex("0x1.2215f10b80f1bp-17"),
                torch.full((3, 131072), -0.125, dtype=torch.float32).index_fill(
                    1, torch.tensor([17]), 0.0
                ),
                100,
                1,
                [1, 17, 17],
                [True],
            ),
            (
                float.fromhex("0x1.2215f10b80f1cp-17"),
                torch.full((3, 131072), -0.125, dtype=torch.float32).index_fill(
                    1, torch.tensor([17]), 0.0
                ),
                100,
                1,
                [1, 17, 100],
                [False],
            ),
            (
                float.fromhex("0x1.1257f03441b1ep-1"),
                torch.stack(
                    [
                        torch.full((128,), -128.0, dtype=torch.float32).index_fill(
                            0, torch.tensor([17]), 0.0
                        ),
                        torch.full((128,), -128.0, dtype=torch.float32)
                        .index_fill(0, torch.tensor([17]), 0.0)
                        .index_fill(0, torch.tensor([100]), -0.1435546875),
                        torch.full((128,), -128.0, dtype=torch.float32).index_fill(
                            0, torch.tensor([18]), 0.0
                        ),
                    ]
                ),
                100,
                1,
                [1, 17, 18],
                [True],
            ),
            (
                0.9,
                torch.stack(
                    [
                        torch.full((128,), -128.0, dtype=torch.float32).index_fill(
                            0, torch.tensor([17]), 0.0
                        ),
                        torch.full((128,), -128.0, dtype=torch.float32)
                        .index_fill(0, torch.tensor([17]), 0.0)
                        .index_fill(0, torch.tensor([100]), -0.1435546875)
                        .index_fill(0, torch.tensor([19]), -36.25),
                        torch.full((128,), -128.0, dtype=torch.float32)
                        .index_fill(0, torch.tensor([18]), 0.0)
                        .index_fill(0, torch.tensor([100]), -0.1435546875),
                    ]
                ),
                100,
                1,
                [1, 100, 18],
                [False],
            ),
            (
                0.0,
                torch.full((3, 4), -torch.inf, dtype=torch.float32).index_fill(
                    1, torch.tensor([0]), 0.0
                ),
                0,
                2,
                [2, 1, 1],
                [True],
            ),
            (
                0.9,
                torch.full((3, 4), -torch.inf, dtype=torch.float32).index_fill(
                    1, torch.tensor([0]), 0.0
                ),
                0,
                2,
                [2, 1, 0],
                [False],
            ),
            (
                float.fromhex("0x0.33802fd28b3c2p-1022"),
                torch.full((3, 128), -100.0, dtype=torch.float32)
                .index_fill(1, torch.tensor([17]), 0.0)
                .index_fill(1, torch.tensor([100]), 710.0),
                100,
                1,
                [1, 17, 17],
                [True],
            ),
            (
                float.fromhex("0x0.33802fd28b3c4p-1022"),
                torch.full((3, 128), -100.0, dtype=torch.float32)
                .index_fill(1, torch.tensor([17]), 0.0)
                .index_fill(1, torch.tensor([100]), 710.0),
                100,
                1,
                [1, 17, 100],
                [False],
            ),
        ):
            with self.subTest(threshold=threshold):
                thr_algo = NemotronFastDiffuser(
                    DllmConfig(
                        algorithm="NemotronFastDiffuser",
                        algorithm_config={"threshold": threshold},
                        block_size=3,
                        mask_id=mask_id,
                        max_running_requests=1,
                        first_done_first_out_mode=True,
                        requires_separate_context_encoding=True,
                    )
                )
                batch = SimpleNamespace(
                    input_ids=torch.tensor([seed_id, mask_id, mask_id])
                )
                done = thr_algo.step(batch, logits, [{}])
                self.assertEqual(done, expected_done)
                self.assertEqual(batch.input_ids.tolist(), expected_ids)

        nf_algo = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={"threshold": 0.9},
                block_size=4,
                mask_id=0,
                max_running_requests=1,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        for bad_tok, bad_val, first_expected in (
            (3, float("nan"), 3),
            (0, float("nan"), 1),
            (4, float("inf"), 4),
        ):
            for bad_first in (False, True):
                with self.subTest(
                    bad_tok=bad_tok, bad_val=bad_val, bad_first=bad_first
                ):
                    nf_logits = torch.full((4, 16), -10.0, dtype=torch.float32)
                    nf_logits[0, 8] = 10.0
                    weak_idx, bad_idx, strong_idx = (
                        (2, 1, 3) if bad_first else (1, 2, 3)
                    )
                    nf_logits[weak_idx, 2] = -2.0
                    nf_logits[weak_idx, 6] = -2.0
                    nf_logits[weak_idx, 7] = -2.0
                    nf_logits[bad_idx, bad_tok] = bad_val
                    nf_logits[strong_idx, 5] = 0.0
                    nf_logits[strong_idx, 6] = -1.0
                    batch = SimpleNamespace(input_ids=torch.tensor([8, 0, 0, 0]))
                    done = nf_algo.step(batch, nf_logits, [{}])
                    self.assertEqual(done, [False])
                    self.assertEqual(
                        batch.input_ids.tolist(),
                        [8, first_expected, 0, 0] if bad_first else [8, 0, 0, 5],
                    )

        perm_vocab = 8192
        perm_half = (perm_vocab - 2) // 2
        row_contig = torch.empty(perm_vocab, dtype=torch.float32)
        row_contig[0], row_contig[1] = 0.0, -0.5
        row_contig[2 : 2 + perm_half] = -24.0
        row_contig[2 + perm_half :] = -32.0
        row_inter = torch.empty(perm_vocab, dtype=torch.float32)
        row_inter[0], row_inter[1] = 0.0, -0.5
        row_inter[2::2] = -24.0
        row_inter[3::2] = -32.0
        row_clear = torch.full((perm_vocab,), -64.0, dtype=torch.float32)
        row_clear[1] = 20.0
        saved_threads = torch.get_num_threads()
        try:
            for num_threads in (1, 4):
                torch.set_num_threads(num_threads)
                for perm_thr, perm_logits, init_ids, exp_ids in (
                    (
                        float.fromhex("0x1.829a02f53e890p-2"),
                        torch.stack([row_clear, row_contig, row_inter, row_clear]),
                        [1, 0, 0, 0],
                        [1, 0, 0, 1],
                    ),
                    (
                        0.9,
                        torch.stack([row_clear, row_contig, row_inter, row_clear]),
                        [1, 0, 0, 1],
                        [1, 1, 0, 1],
                    ),
                ):
                    with self.subTest(perm_thr=perm_thr, num_threads=num_threads):
                        perm_algo = NemotronFastDiffuser(
                            DllmConfig(
                                algorithm="NemotronFastDiffuser",
                                algorithm_config={"threshold": perm_thr},
                                block_size=4,
                                mask_id=0,
                                max_running_requests=1,
                                first_done_first_out_mode=True,
                                requires_separate_context_encoding=True,
                            )
                        )
                        batch = SimpleNamespace(input_ids=torch.tensor(init_ids))
                        done = perm_algo.step(batch, perm_logits, [{}])
                        self.assertEqual(done, [False])
                        self.assertEqual(batch.input_ids.tolist(), exp_ids)
        finally:
            torch.set_num_threads(saved_threads)

        import sglang.kernels as kernels
        import sglang.kernels.ops.sampling as sampling

        spec = kernels.select_kernel("sampling.nemotron_diffusion_step")
        self.assertIs(spec.backend, kernels.KernelBackend.TRITON)
        resolved = kernels.get_kernel(
            "sampling.nemotron_diffusion_step", kernels.KernelBackend.TRITON
        )
        self.assertTrue(callable(resolved))
        self.assertTrue(callable(sampling.nemotron_diffusion_step))
        self.assertTrue(
            spec.is_available(
                kernels.PlatformInfo(
                    device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0
                )
            )
        )
        self.assertFalse(spec.is_available(kernels.PlatformInfo(device_type="cpu")))

        from sglang.kernels.ops.sampling.nemotron_diffusion_step_triton import (
            _choose_split_dd,
        )

        for v_sz, bs, n_rows, sms, l2, exp_split in (
            (131072, 1, 32, 132, 60 << 20, 32),
            (262144, 1, 32, 148, 128 << 20, 64),
            (32768, 1, 32, 132, 60 << 20, 16),
            (131072, 1, 1025, 24, 4 << 20, 16),
            (131072, 1, 8192, 132, 4 << 20, 2),
        ):
            with self.subTest(split_dd_case=(v_sz, bs, n_rows, sms, l2)):
                got = _choose_split_dd(v_sz, bs, n_rows, sms, 32, l2)
                self.assertEqual(got, exp_split)
                self.assertLessEqual(40 * n_rows * got, l2 // 4)

    def test_context_seeds_survive_scheduler_handoff_and_batched_denoising(self):
        algorithm = NemotronFastDiffuser(
            DllmConfig(
                algorithm="NemotronFastDiffuser",
                algorithm_config={"threshold": 0.9},
                block_size=4,
                mask_id=3,
                max_running_requests=2,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
            )
        )
        context_logits = torch.tensor([[0.0, 0.0, 5.0, -5.0], [5.0, 0.0, 0.0, -5.0]])
        block_logits = torch.tensor(
            [
                [
                    [0.0, 5.0, 0.0, -10.0],
                    [4.0, 0.0, 0.0, -10.0],
                    [0.0, 4.0, 0.0, -10.0],
                    [0.0, 0.0, 1.0, -10.0],
                ],
                [
                    [0.0, 0.0, 4.0, -10.0],
                    [0.0, 1.0, 0.0, -10.0],
                    [0.0, 0.0, 2.0, -10.0],
                    [4.0, 0.0, 0.0, -10.0],
                ],
            ]
        )

        def forward(batch, pp_proxy_tensors=None):
            output = (
                LogitsProcessorOutput(
                    full_logits=block_logits[-batch.batch_size :].flatten(0, 1),
                    next_token_logits=None,
                )
                if batch.forward_mode.is_dllm_extend()
                else LogitsProcessorOutput(next_token_logits=context_logits)
            )
            return SimpleNamespace(logits_output=output, can_run_graph=False)

        embedding = torch.nn.Embedding(7, 2)
        runner = SimpleNamespace(
            forward=forward,
            model=SimpleNamespace(get_input_embeddings=lambda: embedding),
        )
        context_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, input_ids=torch.tensor([5, 6])
        )
        result = algorithm.run(runner, context_batch)
        requests = [SimpleNamespace(dllm_algo_state=None) for _ in range(2)]
        scheduler = SimpleNamespace(
            dllm_config=SimpleNamespace(requires_separate_context_encoding=True),
            metrics_reporter=SimpleNamespace(report_prefill_stats=Mock()),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=requests,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        with get_context().override_server_args(disable_overlap_schedule=True):
            SchedulerDllmMixin.process_batch_result_dllm(
                scheduler,
                batch,
                SimpleNamespace(
                    copy_done=None,
                    dllm_algo_state=result[3],
                    can_run_cuda_graph=False,
                ),
            )
        states = [request.dllm_algo_state for request in requests]
        inputs = torch.zeros(8, dtype=torch.long)
        denoise_batch = SimpleNamespace(
            forward_mode=ForwardMode.DLLM_EXTEND, input_ids=inputs, batch_size=2
        )
        for expected in (
            [[2, 0, 1, 3], [0, 3, 3, 0]],
            [[2, 0, 1, 2], [0, 3, 2, 0]],
        ):
            output = algorithm.run(runner, denoise_batch, states)
            self.assertEqual(inputs.view(2, 4).tolist(), expected)
            states = output[3]
        self.assertEqual(output[2], [4, 0])
        self.assertIsNone(states[0])
        remaining = SimpleNamespace(
            forward_mode=ForwardMode.DLLM_EXTEND,
            input_ids=inputs.view(2, 4)[1].clone(),
            batch_size=1,
        )
        final = algorithm.run(runner, remaining, states[1:])
        self.assertEqual(final[2], [4])
        self.assertEqual(remaining.input_ids.tolist(), [0, 1, 2, 0])


class TestNemotronLinearSpec(CustomTestCase):
    def test_beam_shared_context_preserves_flashinfer_graph_variants(self):
        """Self-speculation needs both attention modes when beam sharing is enabled."""
        from sglang.srt.beam_search.shared_context_backend import (
            BeamSharedContextFlashInferAttnBackend,
        )
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.attention_registry import (
            create_flashinfer_backend,
        )
        from sglang.srt.layers.attention.nemotron_linear_spec_backend import (
            NemotronLinearSpecFlashInferBackend,
        )

        runner = SimpleNamespace(
            use_mla_backend=False,
            init_new_workspace=False,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["NemotronLabsDiffusionModel"]),
            ),
        )
        with (
            get_context().override_server_args(dllm_algorithm="NemotronLinearSpec"),
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(True),
            patch.object(
                NemotronLinearSpecFlashInferBackend, "__init__", return_value=None
            ),
            patch.object(
                BeamSharedContextFlashInferAttnBackend, "__init__", return_value=None
            ),
        ):
            backend = create_flashinfer_backend(runner)
            self.assertIsInstance(backend, NemotronLinearSpecFlashInferBackend)

    def test_verification_commits_only_matching_prefix_and_carries_correction(self):
        algorithm = NemotronLinearSpec(
            DllmConfig(
                algorithm="NemotronLinearSpec",
                algorithm_config={},
                block_size=4,
                mask_id=0,
                max_running_requests=3,
                first_done_first_out_mode=True,
                requires_separate_context_encoding=True,
                retains_causal_prefix=True,
            )
        )
        embedding = torch.nn.Embedding(8, 2)
        context_tokens = torch.tensor([4, 5, 6])
        draft_tokens = torch.tensor([[7, 1, 2, 3]] * 3)
        verify_tokens = torch.tensor([[6, 2, 3, 7], [1, 6, 3, 7], [1, 2, 3, 7]])
        phases = []

        def logits(tokens):
            return torch.nn.functional.one_hot(tokens, num_classes=8).float() * 20

        def forward(batch, pp_proxy_tensors=None):
            if not batch.forward_mode.is_dllm_extend():
                output = LogitsProcessorOutput(next_token_logits=logits(context_tokens))
            else:
                phases.append(batch.dllm_is_causal)
                torch.testing.assert_close(
                    batch.input_embeds, embedding(batch.input_ids)
                )
                if batch.dllm_is_causal:
                    self.assertEqual(
                        batch.input_ids.view(3, 4).tolist(),
                        [[4, 1, 2, 3], [5, 1, 2, 3], [6, 1, 2, 3]],
                    )
                    tokens = verify_tokens
                else:
                    self.assertEqual(
                        batch.input_ids.view(3, 4).tolist(),
                        [[4, 0, 0, 0], [5, 0, 0, 0], [6, 0, 0, 0]],
                    )
                    tokens = draft_tokens
                output = LogitsProcessorOutput(
                    next_token_logits=None, full_logits=logits(tokens).flatten(0, 1)
                )
            return SimpleNamespace(logits_output=output, can_run_graph=False)

        runner = SimpleNamespace(
            forward=forward,
            model=SimpleNamespace(get_input_embeddings=lambda: embedding),
        )
        context = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        states = algorithm.run(runner, context)[3]
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DLLM_EXTEND,
            input_ids=torch.zeros(12, dtype=torch.int64),
            batch_size=3,
            dllm_is_causal=False,
        )
        result = algorithm.run(runner, batch, states)
        self.assertEqual(phases, [False, True])
        self.assertEqual(result[2], [1, 2, 4])
        self.assertEqual([state["seed"].item() for state in result[3]], [6, 6, 7])
        self.assertFalse(batch.dllm_is_causal)


if __name__ == "__main__":
    unittest.main()
