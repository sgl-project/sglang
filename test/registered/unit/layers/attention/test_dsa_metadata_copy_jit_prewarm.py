import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest

from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
    _jit_fused_metadata_copy_module,
    _jit_fused_metadata_copy_multi_module,
)
from sglang.srt.layers.attention.dsa import dsa_metadata_manager
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnMultiStepBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _submitted(
    *,
    num_steps=5,
    page_size=64,
    decode_backend="trtllm",
    algo="EAGLE",
    draft_backend=None,
    attention=("dsa", "dsa"),
    disable_cuda_graph=False,
    cuda=True,
    device="cuda",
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
    runner = SimpleNamespace(
        device=device,
        model_config=SimpleNamespace(hf_config=hf_config),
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
        mock.patch.object(dsa_metadata_manager.warmup, "submit") as submit,
    ):
        dsa_metadata_manager.prewarm_dsa_metadata_copy(runner)
    return [call.args[0] for call in submit.call_args_list]


def _keys(**kwargs):
    return [(b.func, b.args) for b in _submitted(**kwargs)]


_MULTI = _jit_fused_metadata_copy_multi_module
_SINGLE = _jit_fused_metadata_copy_module


class TestDsaMetadataCopyJitPrewarm(unittest.TestCase):
    def test_prewarm_matches_runtime_replay_selection(self):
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
                        requires_eager_metadata=False,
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
                    runner._shares_step_metadata = (
                        DeepseekSparseAttnMultiStepBackend._decide_shared_step_metadata(
                            runner
                        )
                    )
                    runner._share_step_metadata = lambda bs: (
                        DeepseekSparseAttnMultiStepBackend._share_step_metadata(
                            runner, bs
                        )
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

    def test_reuses_builder_identity_for_same_key(self):
        first = _submitted()
        second = _submitted()
        self.assertEqual(len(first), 1)
        self.assertIs(first[0], second[0])

    def test_selector_multi_and_single_without_shared_step_metadata(self):
        self.assertEqual(
            dsa_metadata_manager.select_dsa_metadata_copy_keys(
                5,
                draft_chain=False,
                kpool_fusion=False,
                shares_step_metadata=False,
                has_real_page_table=True,
                has_flashmla=False,
            ),
            ((True, False), (0, True, False)),
        )
        self.assertEqual(
            dsa_metadata_manager.select_dsa_metadata_copy_keys(
                4,
                draft_chain=False,
                kpool_fusion=False,
                shares_step_metadata=False,
                has_real_page_table=True,
                has_flashmla=False,
            ),
            ((True, False),),
        )
        self.assertEqual(
            dsa_metadata_manager.select_dsa_metadata_copy_keys(
                3,
                draft_chain=False,
                kpool_fusion=False,
                shares_step_metadata=False,
                has_real_page_table=True,
                has_flashmla=False,
            ),
            ((0, True, False),),
        )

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
        self.assertEqual(
            _keys(page_size=128, index_kpool=2), [(_SINGLE, (0, True, False))]
        )
        self.assertEqual(
            _keys(index_kpool=2),
            [(_SINGLE, (0, True, False))],
        )

    def test_draft_backend_override(self):
        self.assertEqual(_keys(draft_backend="fa3"), [])
        self.assertEqual(
            _keys(draft_backend="dsa", attention=("fa3", "fa3")),
            [(_SINGLE, (0, True, False))],
        )

    def test_skips_unsupported_configs(self):
        for kwargs in (
            dict(cuda=False),
            dict(device="cpu"),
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
    sys.exit(pytest.main([__file__]))
