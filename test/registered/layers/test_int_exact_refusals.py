"""quantization="int_exact" refuses what it does not make exact: the startup check lists every
such setting, requests the exact sampler does not implement are refused, and layers without an
exact form raise instead of running their batch-dependent default kernel."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.arg_utils import field_names
from sglang.srt.arg_groups.int_exact_hook import _int_exact_problems
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.int_exact import request_problem
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _cfg(**overrides):
    base = dict(
        quantization="int_exact",
        attention_backend="int_exact",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        kv_cache_dtype="auto",
        enable_torch_compile=False,
        speculative_algorithm=None,
        enable_lora=None,
        lora_paths=None,
        enable_watermark=False,
        enable_custom_logit_processor=False,
        enable_mis=False,
        is_embedding=False,
        dllm_algorithm=None,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        enable_amd_monokernel=False,
        enable_megakernel=False,
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        enable_flexkv=False,
        enable_hisparse=False,
        disaggregation_mode="null",
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _model(
    archs=("Qwen3ForCausalLM",),
    tied=False,
    hybrid_swa=False,
    context_len=40960,
    head_dim=128,
    rope_scaling=None,
):
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=list(archs)),
        hf_text_config=SimpleNamespace(
            tie_word_embeddings=tied, rope_scaling=rope_scaling
        ),
        is_hybrid_swa=hybrid_swa,
        context_len=context_len,
        head_dim=head_dim,
    )


class TestIntExactStartupCheck(CustomTestCase):
    def setUp(self):
        self._aiter = envs.SGLANG_USE_AITER.override(False)
        self._aiter.__enter__()

    def tearDown(self):
        self._aiter.__exit__(None, None, None)

    def test_supported_setup_has_no_problem(self):
        self.assertEqual(_int_exact_problems(_cfg(), _model()), [])
        phi = _model(archs=("Phi3ForCausalLM",))
        self.assertEqual(_int_exact_problems(_cfg(), phi), [])

    def test_each_unsupported_setting_is_named(self):
        cases = {
            "attention-backend": (_cfg(attention_backend="triton"), _model()),
            "decode-attention-backend": (
                _cfg(decode_attention_backend="aiter"),
                _model(),
            ),
            "kv-cache-dtype": (_cfg(kv_cache_dtype="bf16"), _model()),
            "torch-compile": (_cfg(enable_torch_compile=True), _model()),
            "speculative": (_cfg(speculative_algorithm="EAGLE"), _model()),
            "LoRA": (_cfg(lora_paths=["adapter"]), _model()),
            "watermark": (_cfg(enable_watermark=True), _model()),
            "custom-logit-processor": (
                _cfg(enable_custom_logit_processor=True),
                _model(),
            ),
            "enable-mis": (_cfg(enable_mis=True), _model()),
            "is-embedding": (_cfg(is_embedding=True), _model()),
            "dllm": (_cfg(dllm_algorithm="LowConfidence"), _model()),
            "two-batch-overlap": (_cfg(enable_two_batch_overlap=True), _model()),
            "single-batch-overlap": (_cfg(enable_single_batch_overlap=True), _model()),
            "monokernel": (_cfg(enable_amd_monokernel=True), _model()),
            "megakernel": (_cfg(enable_megakernel=True), _model()),
            "hierarchical-cache": (_cfg(enable_hierarchical_cache=True), _model()),
            "lmcache": (_cfg(enable_lmcache=True), _model()),
            "flexkv": (_cfg(enable_flexkv=True), _model()),
            "hisparse": (_cfg(enable_hisparse=True), _model()),
            "disaggregation": (_cfg(disaggregation_mode="prefill"), _model()),
            "tp-size": (_cfg(tp_size=2), _model()),
            "architecture": (_cfg(), _model(archs=("Qwen3MoeForCausalLM",))),
            "context length": (_cfg(), _model(context_len=262144)),
            "sliding-window": (_cfg(), _model(hybrid_swa=True)),
            "tied": (_cfg(), _model(tied=True)),
            # Phi-3-mini: D = 96, which the Triton kernels cannot tile
            "head_dim": (_cfg(), _model(archs=("Phi3ForCausalLM",), head_dim=96)),
            # Phi-3 128k: switches its cos / sin table across the whole batch
            "longrope": (
                _cfg(),
                _model(archs=("Phi3ForCausalLM",), rope_scaling={"type": "longrope"}),
            ),
            # the backend alone: float layers would read and write the pool it keeps codes in
            "without --quantization": (_cfg(quantization=None), _model()),
        }
        for needle, (cfg, model) in cases.items():
            with self.subTest(needle=needle):
                problems = _int_exact_problems(cfg, model)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(needle, problems[0])

    def test_every_setting_read_is_a_server_argument(self):
        # The startup check reads ServerArgs fields directly; a renamed or removed field
        # must fail here, not at the first int_exact launch.
        from sglang.srt.server_args import ServerArgs

        self.assertEqual(set(vars(_cfg())) - field_names(ServerArgs), set())

    def test_rust_server_is_refused(self):
        # its routes skip the Python request checks (penalties, scoring)
        with envs.SGLANG_RUST_SERVER.override(True):
            problems = _int_exact_problems(_cfg(), _model())
        self.assertEqual(len(problems), 1)
        self.assertIn("SGLANG_RUST_SERVER", problems[0])

    def test_aiter_is_refused(self):
        with envs.SGLANG_USE_AITER.override(True):
            problems = _int_exact_problems(_cfg(), _model())
        self.assertEqual(len(problems), 1)
        self.assertIn("AITER", problems[0])

    def test_all_problems_reported_at_once(self):
        problems = _int_exact_problems(
            _cfg(tp_size=2, enable_torch_compile=True),
            _model(archs=("Qwen3MoeForCausalLM",)),
        )
        self.assertEqual(len(problems), 3)


class TestIntExactRequestProblem(CustomTestCase):
    def test_plain_requests_pass(self):
        self.assertIsNone(request_problem(None, {"temperature": 0}))
        self.assertIsNone(request_problem([False, False], [{"temperature": 0.7}, {}]))
        # Logprobs of generated tokens take the exact path.
        self.assertIsNone(
            request_problem(None, {"max_new_tokens": 8}, top_logprobs_num=5)
        )

    def test_each_unsupported_request_is_named(self):
        cases = {
            "return_sampling_mask": dict(return_sampling_mask=[False, True]),
            "watermark": dict(sampling_params=[{}, {"watermark": {"gamma": 0.25}}]),
            "top-level watermark": dict(watermark={"gamma": 0.25}),
            "penalties": dict(sampling_params={"repetition_penalty": 1.1}),
            "beam search": dict(sampling_params={"beam_width": 4}),
            "scoring path": dict(
                sampling_params={"max_new_tokens": 0}, token_ids_logprob=[[1, 2]]
            ),
        }
        expected = {"top-level watermark": "watermark", "penalties": "penalties"}
        for name, kw in cases.items():
            with self.subTest(case=name):
                args = dict(return_sampling_mask=None, sampling_params={})
                args.update(kw)
                problem = request_problem(
                    args.pop("return_sampling_mask"),
                    args.pop("sampling_params"),
                    **args,
                )
                self.assertIsNotNone(problem)
                needle = expected.get(name, name.split(" path")[0])
                self.assertIn(needle.split()[0], problem)


if __name__ == "__main__":
    unittest.main()
