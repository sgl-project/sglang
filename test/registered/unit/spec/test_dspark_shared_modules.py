import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ExternalTarget(torch.nn.Module):
    """An external-package target whose `lm_head` forward is target-only."""

    def __init__(self, shared_modules) -> None:
        super().__init__()
        self.lm_head = torch.nn.Linear(2, 3)
        self.embed = torch.nn.Embedding(3, 2)
        self.shared_modules = shared_modules

    def get_input_embeddings(self):
        return self.embed

    def get_dspark_shared_modules(self):
        return self.shared_modules


class _HeadAdapter(torch.nn.Module):
    """A head adapter carrying everything the draft reads, like the ATOM bridge's."""

    def __init__(self, *, with_shard_fields: bool = True) -> None:
        super().__init__()
        self.head = torch.nn.Linear(2, 3, bias=False)
        self.quant_method = None
        self.org_vocab_size = 3
        if with_shard_fields:
            self.tp_size = 1
            self.num_embeddings_per_partition = 3
            self.num_embeddings_padded = 3
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=0, org_vocab_end_index=3
            )

    @property
    def weight(self) -> torch.Tensor:
        return self.head.weight


class DSparkSharedModulesTest(CustomTestCase):
    def test_the_provider_hook_wins_over_lm_head_and_input_embeddings(self) -> None:
        """An external target's raw vocab modules must reach the draft, not its
        `lm_head` / `get_input_embeddings`, which may postprocess."""
        raw_embed, raw_head = torch.nn.Embedding(3, 2), _HeadAdapter()
        target = _ExternalTarget((raw_embed, raw_head))
        worker = object.__new__(DSparkWorkerV2)

        embed_tokens, lm_head = worker._resolve_target_dspark_modules(
            target, markov_tp_shard=False
        )

        self.assertIs(embed_tokens, raw_embed)
        self.assertIs(lm_head, raw_head)

    def test_a_malformed_provider_result_is_rejected(self) -> None:
        worker = object.__new__(DSparkWorkerV2)
        for bad in ([torch.nn.Embedding(3, 2), torch.nn.Linear(2, 3)], (None,)):
            with (
                self.subTest(result=bad),
                self.assertRaisesRegex(
                    RuntimeError, r"_ExternalTarget\.get_dspark_shared_modules\(\)"
                ),
            ):
                worker._resolve_target_dspark_modules(
                    _ExternalTarget(bad), markov_tp_shard=False
                )


class ProviderModulesValidationTest(CustomTestCase):
    def _validate(self, embed, head, *, markov_tp_shard: bool = True) -> None:
        worker = object.__new__(DSparkWorkerV2)
        worker._resolve_target_dspark_modules(
            _ExternalTarget((embed, head)), markov_tp_shard=markov_tp_shard
        )

    def test_a_complete_head_adapter_is_accepted(self) -> None:
        head = _HeadAdapter()
        self._validate(torch.nn.Embedding(3, 2), head)
        self._validate(torch.nn.Embedding(3, 2), head, markov_tp_shard=False)

    def test_a_missing_embedding_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"callable embedding"):
            self._validate(None, _HeadAdapter())

    def test_a_non_callable_embedding_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"callable embedding.*object"):
            self._validate(object(), _HeadAdapter())

    def test_a_missing_head_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"must return an lm_head"):
            self._validate(torch.nn.Embedding(3, 2), None)

    def test_a_plain_linear_head_names_the_missing_fields(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            r"_ExternalTarget.*Linear\) missing quant_method, org_vocab_size, "
            r"tp_size, num_embeddings_per_partition, num_embeddings_padded, "
            r"shard_indices",
        ):
            self._validate(torch.nn.Embedding(3, 2), torch.nn.Linear(2, 3))

    def test_a_head_without_shard_metadata_needs_the_shard_off(self) -> None:
        head = _HeadAdapter(with_shard_fields=False)
        with self.assertRaisesRegex(
            RuntimeError,
            r"missing tp_size, num_embeddings_per_partition.*"
            r"SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD=0",
        ):
            self._validate(torch.nn.Embedding(3, 2), head)
        self._validate(torch.nn.Embedding(3, 2), head, markov_tp_shard=False)

    def test_incomplete_shard_indices_are_named(self) -> None:
        head = _HeadAdapter()
        head.shard_indices = SimpleNamespace(org_vocab_start_index=0)
        with self.assertRaisesRegex(
            RuntimeError, r"missing shard_indices\.org_vocab_end_index"
        ):
            self._validate(torch.nn.Embedding(3, 2), head)

    def test_the_head_adapter_projects_through_the_draft_helper(self) -> None:
        from sglang.srt.models.dspark import project_through_lm_head

        head = _HeadAdapter()
        hidden = torch.randn(4, 2)
        spec = SimpleNamespace(speculative_dspark_lm_head_dtype=None)
        with mock.patch("sglang.srt.models.dspark.get_spec", return_value=spec):
            out = project_through_lm_head(hidden, head)
        torch.testing.assert_close(out, hidden @ head.weight.T)

    def test_the_head_adapter_attaches_to_the_draft_with_the_markov_shard(
        self,
    ) -> None:
        from sglang.srt.models.deepseek_v4_dspark import (
            DeepseekV4ForCausalLMDSpark,
            DSparkV4MarkovHead,
        )

        # Skip the heavy constructors; attach_shared_modules and
        # configure_tp_shard run for real.
        markov_head = object.__new__(DSparkV4MarkovHead)
        torch.nn.Module.__init__(markov_head)
        markov_head.vocab_size = 3
        markov_head._opt_markov_w2_tp_shard = True
        markov_head._tp_shard = None
        markov_head._shard_group = None
        draft = object.__new__(DeepseekV4ForCausalLMDSpark)
        torch.nn.Module.__init__(draft)
        draft.markov_head = markov_head
        draft.uses_own_vocab_modules = False
        group = SimpleNamespace(world_size=1)
        parallel = SimpleNamespace(tp_group=group, attn_tp_group=group)
        embed, head = torch.nn.Embedding(3, 2), _HeadAdapter()

        with mock.patch(
            "sglang.srt.models.deepseek_v4_dspark.get_parallel", return_value=parallel
        ), mock.patch(
            "sglang.srt.models.deepseek_v4_dspark.lm_head_vp_spans_replicas",
            return_value=False,
        ):
            draft.attach_shared_modules(embed_tokens=embed, lm_head=head)

        self.assertIs(draft.embed_tokens, embed)
        self.assertIs(draft.lm_head, head)
        shard = markov_head._tp_shard
        self.assertEqual(
            (shard.tp_size, shard.org_vocab_start, shard.org_vocab_end),
            (1, 0, 3),
        )
        self.assertEqual(shard.num_embeddings_per_partition, 3)
        self.assertEqual(shard.num_embeddings_padded, 3)


class _StopAtHelper(Exception):
    pass


class DSparkRocmDefaultsTest(CustomTestCase):
    def test_the_draft_constructor_applies_the_rocm_defaults_first(self) -> None:
        """An external target (e.g. ATOM) never builds `DeepseekV4ForCausalLM`,
        so the draft is what sets the CK flag before its `wkv` is postprocessed."""
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        helper = mock.Mock(side_effect=_StopAtHelper)
        with mock.patch(
            "sglang.srt.models.deepseek_v4_dspark.apply_deepseek_v4_rocm_defaults",
            helper,
        ):
            # Anything the constructor does before the helper would fail on
            # this empty config with a different error.
            with self.assertRaises(_StopAtHelper):
                DeepseekV4ForCausalLMDSpark(SimpleNamespace())
        helper.assert_called_once_with()

    def test_the_helper_forces_ck_only_on_hip(self) -> None:
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.models import deepseek_v4

        self.addCleanup(setattr, fp8_utils, "_FORCE_CK_W8A8", fp8_utils._FORCE_CK_W8A8)
        with (
            mock.patch("sglang.kernels.ops.attention.dsv4.rope.set_batched_rope"),
            mock.patch.object(fp8_utils, "set_dense_mxscale"),
            mock.patch(
                "sglang.srt.models.deepseek_common.amd.aiter_intree_tune."
                "install_aiter_intree_tune"
            ),
        ):
            for is_hip in (False, True):
                with (
                    self.subTest(is_hip=is_hip),
                    mock.patch.object(deepseek_v4, "_is_hip", is_hip),
                ):
                    fp8_utils._FORCE_CK_W8A8 = False
                    deepseek_v4.apply_deepseek_v4_rocm_defaults()
                    self.assertIs(fp8_utils._FORCE_CK_W8A8, is_hip)


if __name__ == "__main__":
    unittest.main()
