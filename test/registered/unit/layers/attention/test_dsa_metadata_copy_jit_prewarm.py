import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
    _jit_fused_metadata_copy_module,
    _jit_fused_metadata_copy_multi_module,
)
from sglang.srt.layers.attention.dsa import dsa_metadata_manager
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnMultiStepBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _keys(
    *,
    num_steps=5,
    page_size=64,
    decode_backend="trtllm",
    algo="EAGLE",
    draft_backend=None,
    attention=("dsa", "dsa"),
    disable_cuda_graph=False,
    cuda=True,
    dsa=True,
    **hf_overrides,
):
    hf_config = SimpleNamespace(index_topk=2048, **hf_overrides)
    spec = SimpleNamespace(
        speculative_algorithm=algo,
        speculative_draft_attention_backend=draft_backend,
        speculative_num_steps=num_steps,
    )
    exec_ = SimpleNamespace(
        graph=SimpleNamespace(disable_cuda_graph=disable_cuda_graph),
        kernel=SimpleNamespace(dsa_decode_backend=decode_backend),
    )
    with (
        mock.patch.object(dsa_metadata_manager, "is_cuda", return_value=cuda),
        mock.patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=dsa),
        mock.patch("sglang.srt.runtime_context.get_spec", return_value=spec),
        mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_),
        mock.patch(
            "sglang.srt.runtime_context.get_schedule",
            return_value=SimpleNamespace(page_size=page_size),
        ),
        mock.patch(
            "sglang.srt.runtime_context.attention_backends", return_value=attention
        ),
    ):
        builders = dsa_metadata_manager.dsa_metadata_copy_jit_prewarm_builders(
            SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))
        )
    return [(b.func, b.args) for b in builders]


_MULTI = _jit_fused_metadata_copy_multi_module
_SINGLE = _jit_fused_metadata_copy_module


class TestDsaMetadataCopyJitPrewarmProvider(unittest.TestCase):
    def test_provider_matches_runtime_replay_selection(self):
        for steps in (2, 3, 4, 5):
            for page, decode in ((1, "trtllm"), (64, "flashmla_kv")):
                with self.subTest(steps=steps, page=page, decode=decode):
                    keys = []
                    flashmla = (
                        SimpleNamespace(num_splits=object(), flashmla_metadata=object())
                        if decode == "flashmla_kv"
                        else None
                    )
                    metadata = mock.Mock(flashmla_metadata=flashmla)
                    precomputed = mock.Mock(
                        real_page_table=object() if page > 1 else None,
                        flashmla_metadata=flashmla,
                    )
                    backend = mock.Mock(
                        draft_decode_len=0,
                        experimental_kpool_metadata_fusion=False,
                        decode_cuda_graph_metadata={1: metadata},
                    )
                    backend._precompute_replay_metadata.return_value = precomputed
                    backend.init_forward_metadata_replay_cuda_graph_from_precomputed.side_effect = (
                        lambda **_: keys.append(
                            (_SINGLE, (0, page > 1, flashmla is not None))
                        )
                    )
                    runner = SimpleNamespace(
                        speculative_num_steps=steps,
                        attn_backends=[backend] * (steps - 1),
                    )
                    with mock.patch(
                        "sglang.kernels.ops.attention.dsa.fused_metadata_copy.fused_metadata_copy_multi_cuda",
                        side_effect=lambda *args: keys.append(
                            (_MULTI, (args[5] is not None, args[6] is not None))
                        ),
                    ):
                        DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay(
                            runner,
                            mock.Mock(batch_size=1),
                        )
                    self.assertEqual(
                        _keys(num_steps=steps, page_size=page, decode_backend=decode),
                        list(dict.fromkeys(keys)),
                    )

    def test_glm53_keys(self):
        # GLM-5.3 on B300: EAGLE, 5 steps, page 64, trtllm decode. The cold-start
        # inventory built fused_metadata_copy_multi_true_false and
        # fused_metadata_copy_0_true_false.
        self.assertEqual(
            _keys(), [(_MULTI, (True, False)), (_SINGLE, (0, True, False))]
        )

    def test_step_count_picks_multi_and_single(self):
        self.assertEqual(_keys(num_steps=4), [(_MULTI, (True, False))])
        self.assertEqual(_keys(num_steps=3), [(_SINGLE, (0, True, False))])
        self.assertEqual(_keys(num_steps=2), [(_SINGLE, (0, True, False))])

    def test_page_table_and_flashmla_flags(self):
        self.assertEqual(
            _keys(num_steps=3, page_size=1), [(_SINGLE, (0, False, False))]
        )
        self.assertEqual(
            _keys(num_steps=3, decode_backend="flashmla_kv"),
            [(_SINGLE, (0, True, True))],
        )

    def test_paths_without_multi_copy(self):
        self.assertEqual(
            _keys(dsa_draft_attends_to_own_chain=True), [(_SINGLE, (0, True, False))]
        )
        # KPool metadata fusion needs a physical page of 64 (page_size // index_kpool).
        self.assertEqual(
            _keys(page_size=128, index_kpool=2), [(_SINGLE, (0, True, False))]
        )
        # Physical page 32: no fusion, so the multi copy stays.
        self.assertEqual(
            _keys(index_kpool=2),
            [(_MULTI, (True, False)), (_SINGLE, (0, True, False))],
        )

    def test_draft_backend_override(self):
        self.assertEqual(_keys(draft_backend="fa3"), [])
        self.assertEqual(
            _keys(draft_backend="dsa", attention=("fa3", "fa3")),
            [(_MULTI, (True, False)), (_SINGLE, (0, True, False))],
        )

    def test_skips_unsupported_configs(self):
        for kwargs in (
            dict(cuda=False),
            dict(dsa=False),
            dict(algo=None),
            dict(algo="NGRAM"),
            dict(attention=("fa3", "fa3")),
            dict(disable_cuda_graph=True),
            dict(num_steps=1),
            dict(num_steps=None),
        ):
            with self.subTest(**kwargs):
                self.assertEqual(_keys(**kwargs), [])


if __name__ == "__main__":
    unittest.main()
