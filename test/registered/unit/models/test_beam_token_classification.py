"""BeamForTokenClassification head, /v1/classify, loader, weight updates, and registration on CPU."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from sglang.srt.arg_groups.model_hook import handle_model_capability_adjustments
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.beam import BeamConfig
from sglang.srt.configs.embedding_model_spec import (
    BCGEligibility,
    EmbeddingTask,
    resolve_embedding_model_spec,
)
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import (
    get_hybrid_layer_ids,
    is_generation_model,
    is_hybrid_swa_model,
)
from sglang.srt.entrypoints.openai.protocol import ClassifyRequest
from sglang.srt.entrypoints.openai.serving_classify import OpenAIServingClassify
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_loader.loader import DefaultModelLoader, post_load_weights
from sglang.srt.models.beam import BeamForTokenClassification, BeamModel
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.common import temp_set_env
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, _port_slot_from_visible_gpus

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _tiny_config(layer_types=("sliding_attention", "full_attention")):
    return BeamConfig(
        architectures=["BeamForTokenClassification"],
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=len(layer_types),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        layer_types=list(layer_types),
        mlp_layer_types=["dense"] * len(layer_types),
        num_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        num_labels=3,
    )


# Stands in for the transformer body, which needs GPU attention kernels.
class _TinyBackbone(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.start_layer, self.end_layer = 0, config.num_hidden_layers
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.embed_tokens(input_ids) if input_embeds is None else input_embeds


def _prefill_batch(lengths, prefixes=None):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=[0] * len(lengths) if prefixes is None else prefixes,
    )


# A model without load_weights_partial, as every model but Beam's classifier is.
class _PlainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(8, 3)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for name, weight in weights:
            params[name].data.copy_(weight)


def _send_bucket(updater, named_tensors, path):
    if path == "distributed":
        return updater.load_weights_from_distributed(named_tensors)
    if path == "flattened_bucket":
        bucket = FlattenedTensorBucket(named_tensors=named_tensors)
        named_tensors = {
            "flattened_tensor": bucket.get_flattened_tensor(),
            "metadata": bucket.get_metadata(),
        }
        return updater.update_weights_from_tensor(named_tensors, load_format=path)
    return updater.update_weights_from_tensor(named_tensors)


def _without(state, name):
    return {key: value for key, value in state.items() if key != name}


def _is_score_bias(name):
    return name == "score.bias"


class TestBeamTokenClassification(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(patch("sglang.srt.models.beam.BeamModel", _TinyBackbone))
        self.config = _tiny_config()
        self.model = BeamForTokenClassification(self.config).bfloat16().eval()
        with torch.no_grad():
            self.model.score.weight.normal_(std=0.02)
            self.model.score.bias.normal_(std=0.02)

    def test_returns_raw_logits_with_bias(self):
        with torch.no_grad():
            self.model.score.weight.zero_()
            self.model.score.weight[0, 0] = 1
            self.model.score.weight[1, 1] = -1
            self.model.score.bias.copy_(torch.tensor([-2, 3, 1]))
        hidden = torch.zeros(2, self.config.hidden_size, dtype=torch.bfloat16)
        hidden[:, :2] = torch.tensor([[0, 4], [3, -2]])
        output = self.model(
            torch.tensor([1, 2]),
            torch.arange(2),
            _prefill_batch([2]),
            input_embeds=hidden,
        )
        # Negative and >1 logits catch an activation before /v1/classify's sigmoid.
        expected = torch.tensor([[-2, -1, 1], [1, 5, 1]], dtype=torch.bfloat16)
        self.assertEqual(len(output.embeddings), 1)
        torch.testing.assert_close(output.embeddings[0], expected, rtol=0, atol=0)

    def test_batched_rows_match_each_request_alone(self):
        lengths = [2, 1, 5]
        input_ids = torch.randint(0, self.config.vocab_size, (sum(lengths),))
        batched = self.model(
            input_ids, torch.arange(sum(lengths)), _prefill_batch(lengths)
        )
        self.assertEqual(
            [tuple(rows.shape) for rows in batched.embeddings],
            [(2, 3), (1, 3), (5, 3)],
        )
        for tokens, rows in zip(
            input_ids.split(lengths), batched.embeddings, strict=True
        ):
            alone = self.model(
                tokens, torch.arange(len(tokens)), _prefill_batch([len(tokens)])
            )
            torch.testing.assert_close(rows, alone.embeddings[0], rtol=0, atol=0)

    def test_prefill_graph_padding_is_excluded_from_each_result(self):
        lengths = [2, 3]
        tokens = torch.tensor([1, 2, 3, 4, 5])
        padded = torch.tensor([1, 2, 3, 4, 5, 9, 9, 9])
        outputs = self.model(
            padded, torch.arange(8), _prefill_batch(lengths)
        ).embeddings
        self.assertEqual(len(outputs), len(lengths))
        for rows, ids in zip(outputs, tokens.split(lengths), strict=True):
            alone = self.model(ids, torch.arange(len(ids)), _prefill_batch([len(ids)]))
            torch.testing.assert_close(rows, alone.embeddings[0], rtol=0, atol=0)

    def test_rejects_incomplete_prompts_and_decode(self):
        input_ids = torch.tensor([1, 2])
        with self.assertRaisesRegex(ValueError, "entire prompt"):
            self.model(input_ids, torch.arange(2), _prefill_batch([2], prefixes=[1]))
        with self.assertRaisesRegex(ValueError, "too few input tokens"):
            self.model(input_ids, torch.arange(2), _prefill_batch([3]))

        decode = _prefill_batch([2])
        decode.forward_mode = ForwardMode.DECODE
        for batch, get_embedding in ((decode, True), (_prefill_batch([2]), False)):
            with self.assertRaisesRegex(ValueError, "embedding prefill"):
                self.model(
                    input_ids, torch.arange(2), batch, get_embedding=get_embedding
                )

    def test_loads_trained_classifier_through_beam_loader(self):
        state = self.model.state_dict()
        reloaded = BeamForTokenClassification(self.config).bfloat16().eval()
        self.assertEqual(
            reloaded.load_weights(state.items()),
            {"model.embed_tokens.weight", "score.weight", "score.bias"},
        )
        for name, parameter in reloaded.named_parameters():
            torch.testing.assert_close(parameter, state[name], rtol=0, atol=0)

    def test_registered_as_non_generating_beam_architecture(self):
        architectures = ["BeamForTokenClassification"]
        model_cls, _ = ModelRegistry.resolve_model_cls(architectures)
        self.assertIs(model_cls, BeamForTokenClassification)
        self.assertFalse(is_generation_model(architectures))
        self.assertTrue(is_generation_model(["BeamForCausalLM"]))

        # The registry builds the first declared class, which has no serving spec
        # for a mixed declaration.
        mixed = ["BeamForTokenClassification", "BeamForCausalLM"]
        self.assertIs(ModelRegistry.resolve_model_cls(mixed)[0], model_cls)
        self.config.architectures = mixed
        with self.assertRaisesRegex(ValueError, "requires architectures"):
            BeamForTokenClassification(self.config)

    def test_attention_schedule_matches_beam_causal_lm(self):
        for layer_types in (
            ("sliding_attention", "sliding_attention"),
            ("sliding_attention", "full_attention"),
            ("full_attention", "full_attention"),
        ):
            config = _tiny_config(layer_types)
            with self.subTest(layer_types=layer_types):
                self.assertEqual(
                    is_hybrid_swa_model(["BeamForTokenClassification"], config),
                    is_hybrid_swa_model(["BeamForCausalLM"], config),
                )
                self.assertEqual(
                    get_hybrid_layer_ids(["BeamForTokenClassification"], config),
                    get_hybrid_layer_ids(["BeamForCausalLM"], config),
                )

    def test_rejects_unvalidated_parallelism_and_quantization(self):
        # Each layout pads the prefill or splits its tokens across ranks;
        # moe_dense_tp_size turns on the MLP-sync padding even without attention DP.
        for overrides in (
            {"tp_size": 2, "attn_dp_size": 2, "moe_tp_size": 2},
            {"tp_size": 2, "attn_cp_size": 2, "moe_tp_size": 2},
            {"tp_size": 2, "attn_tp_size": 2, "moe_tp_size": 2, "moe_dense_tp_size": 2},
            {"pp_size": 2},
        ):
            with (
                self.subTest(**overrides),
                get_parallel().override(**overrides),
                self.assertRaisesRegex(NotImplementedError, "parallelism"),
            ):
                BeamForTokenClassification(self.config)
        with self.assertRaisesRegex(NotImplementedError, "Beam supports"):
            BeamModel(self.config, quant_config=Fp8Config())


class TestBeamTokenClassificationWeightUpdates(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(
                model_path="dummy", device="cpu", weight_cache_mode="off"
            )
        )
        self.enterContext(
            get_parallel().override(tp_size=1, pp_size=1, pp_rank=0, tp_rank=0)
        )
        self.enterContext(patch("sglang.srt.models.beam.BeamModel", _TinyBackbone))
        self.enterContext(
            patch("sglang.srt.model_loader.loader.is_cuda_alike", return_value=False)
        )
        self.enterContext(
            patch.object(weight_updater, "get_available_gpu_memory", return_value=0)
        )
        # The buckets hold local tensors; the IPC pickling patch would outlive the test.
        self.enterContext(patch.object(weight_updater, "monkey_patch_torch_reductions"))
        self.config = _tiny_config()
        self.shapes = BeamForTokenClassification(self.config).bfloat16().state_dict()
        self.original = self._state(backbone=1, weight=10, bias=11)
        self.replacement = self._state(backbone=2, weight=20, bias=21)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # A .bin checkpoint, which a safetensors loader cannot read back.
        self.served_path = self._save("served", self.original, "pytorch_model.bin")

    def _state(self, backbone, weight, bias):
        values = {
            "model.embed_tokens.weight": backbone,
            "score.weight": weight,
            "score.bias": bias,
        }
        return {
            name: torch.full_like(t, values[name]) for name, t in self.shapes.items()
        }

    def _save(self, name, state, file_name="model.safetensors"):
        directory = self.root / name
        directory.mkdir()
        if file_name.endswith(".safetensors"):
            save_file(state, str(directory / file_name))
        else:
            torch.save(state, directory / file_name)
        return str(directory)

    def _updater(self, model):
        return weight_updater.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                revision=None,
                model_path=self.served_path,
                quantization=None,
                hf_config=self.config,
            ),
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda model, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: self.fail("the update consulted the runner"),
        )

    def _loaded_model(self, sharded=False):
        model = BeamForTokenClassification(self.config).bfloat16().eval()
        if sharded:
            # ShardedStateLoader copies the state dict, then runs post_load_weights.
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(self.original[name])
            post_load_weights(model)
        else:
            DefaultModelLoader.load_weights_and_postprocess(
                model, self.original.items(), torch.device("cpu")
            )
        return model

    def _assert_weights(self, model, expected):
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter, expected[name]), name)

    def test_startup_load_requires_the_trained_head(self):
        for missing in ("score.weight", "score.bias"):
            model = BeamForTokenClassification(self.config).bfloat16().eval()
            with (
                self.subTest(missing=missing),
                self.assertRaisesRegex(ValueError, missing),
            ):
                DefaultModelLoader.load_weights_and_postprocess(
                    model, _without(self.original, missing).items(), torch.device("cpu")
                )

    def test_online_updates_may_omit_the_head(self):
        """After a sharded-state startup, a bucket without the full head wrote it
        and then reported failure."""
        replacement_path = self._save("replacement", self.replacement)
        bias = self.replacement["score.bias"]
        expected = {**self.original, "score.bias": bias}
        for sharded in (False, True):
            for path in ("distributed", "tensor", "flattened_bucket", "filtered_disk"):
                with self.subTest(sharded=sharded, path=path):
                    model = self._loaded_model(sharded)
                    updater = self._updater(model)
                    if path == "filtered_disk":
                        ok, message = updater.update_weights_from_disk(
                            replacement_path, "auto", weight_name_filter=_is_score_bias
                        )
                    else:
                        ok, message = _send_bucket(
                            updater, [("score.bias", bias.clone())], path
                        )
                    self.assertTrue(ok, message)
                    self._assert_weights(model, expected)

    def test_replacement_without_the_head_changes_no_served_weight(self):
        """An unfiltered replacement missing a required head tensor must fail before
        mutating live weights so prior online updates and the served path stay intact."""
        online_bias = torch.full_like(self.original["score.bias"], 12)
        served = {**self.original, "score.bias": online_bias}
        for file_name, load_format in (
            ("model.safetensors", "safetensors"),
            ("pytorch_model.bin", "auto"),
        ):
            for missing in ("score.weight", "score.bias"):
                with self.subTest(load_format=load_format, missing=missing):
                    model = self._loaded_model()
                    updater = self._updater(model)
                    ok, message = updater.load_weights_from_distributed(
                        [("score.bias", online_bias.clone())]
                    )
                    self.assertTrue(ok, message)
                    path = self._save(
                        f"{load_format}-{missing}",
                        _without(self.replacement, missing),
                        file_name,
                    )
                    with patch.object(
                        DefaultModelLoader, "restore_weights_before_loading"
                    ) as restore:
                        ok, message = updater.update_weights_from_disk(
                            path, load_format
                        )
                    self.assertFalse(ok)
                    self.assertIn(missing, message)
                    restore.assert_not_called()
                    self.assertEqual(updater.model_config.model_path, self.served_path)
                    self._assert_weights(model, served)

    def test_failed_load_rolls_back_through_the_update_loader(self):
        """Mid-load rollback must reuse the update loader without consulting the runner,
        whose startup load config can use a world collective or an initial-load proxy."""
        # Every required weight is present, so the load fails only at score.weight.
        misshapen = {**self.replacement, "score.weight": torch.zeros(4, 8)}
        path = self._save("misshapen", misshapen)
        model = self._loaded_model()
        updater = self._updater(model)

        ok, message = updater.update_weights_from_disk(path, "auto")

        self.assertFalse(ok)
        self.assertIn("Rolling back", message)
        self.assertEqual(updater.model_config.model_path, self.served_path)
        self._assert_weights(model, self.original)

    def test_replacement_commits_its_weights_path_and_config_together(self):
        """Config fields set while selecting the replacement's loader, as FLASH_RL
        sets quantization, never reached the served config after a success."""
        select_loader = weight_updater.get_model_loader

        def select_fp8_loader(load_config, model_config):
            model_config.quantization = "fp8"
            return select_loader(load_config, model_config)

        complete = self._save("complete", self.replacement)
        incomplete = self._save("incomplete", _without(self.replacement, "score.bias"))
        for path, succeeds in ((incomplete, False), (complete, True)):
            with (
                self.subTest(succeeds=succeeds),
                patch.object(
                    weight_updater, "get_model_loader", side_effect=select_fp8_loader
                ),
            ):
                model = self._loaded_model()
                updater = self._updater(model)
                ok, message = updater.update_weights_from_disk(path, "auto")
                self.assertEqual(ok, succeeds, message)
                config = updater.model_config
                self.assertEqual(config.quantization, "fp8" if succeeds else None)
                self.assertEqual(
                    config.model_path, path if succeeds else self.served_path
                )
                self._assert_weights(
                    model, self.replacement if succeeds else self.original
                )

    def test_filtered_update_keeps_the_loader_override(self):
        """A filtered disk update skipped a loader subclass's
        load_weights_and_postprocess for a model without load_weights_partial."""

        class _ShiftingLoader(DefaultModelLoader):
            def load_weights_and_postprocess(self, model, weights, target_device):
                shifted = ((name, weight + 1000) for name, weight in weights)
                super().load_weights_and_postprocess(model, shifted, target_device)

        model = _PlainModel()
        weight = model.score.weight.detach().clone()
        bias = torch.full_like(model.score.bias, 12)
        path = self._save("plain", {"score.weight": weight + 1, "score.bias": bias})
        updater = self._updater(model)
        loader = _ShiftingLoader(LoadConfig(load_format="auto"))

        with patch.object(weight_updater, "get_model_loader", return_value=loader):
            ok, message = updater.update_weights_from_disk(
                path, "auto", weight_name_filter=_is_score_bias
            )

        self.assertTrue(ok, message)
        torch.testing.assert_close(model.score.bias.data, bias + 1000)
        torch.testing.assert_close(model.score.weight.data, weight)


class TestPortSlotFromVisibleGpus(CustomTestCase):
    def test_values_without_a_leading_gpu_index_use_slot_zero(self):
        """An empty CUDA_VISIBLE_DEVICES made importing the test utilities raise
        IndexError, so CPU tests with GPUs hidden failed at collection."""
        for value, slot in (("", 0), ("-1", 0), ("GPU-1234", 0), ("1,2", 1), (None, 0)):
            with self.subTest(value=value), temp_set_env(CUDA_VISIBLE_DEVICES=value):
                self.assertEqual(_port_slot_from_visible_gpus(), slot)


class _BeamTokenizerManager:
    def __init__(self, model, config):
        self.model = model
        self.model_config = SimpleNamespace(
            hf_config=config,
            embedding_model_spec=resolve_embedding_model_spec(
                config.architectures,
                is_embedding_requested=False,
                is_embedding_gemma=False,
            ),
        )
        self.served_model_name = "reflection/Iris-Content-Guard"
        self.model_path = "/models/iris-content-guard"
        self.server_args = None
        self.request_logger = SimpleNamespace(log_requests=False)
        self.requests = []

    async def generate_request(self, obj, request):
        self.requests.append(obj)
        num_tokens = len(obj.input_ids)
        output = self.model(
            torch.tensor(obj.input_ids),
            torch.arange(num_tokens),
            _prefill_batch([num_tokens]),
        )
        yield {
            "embedding": output.embeddings[0].tolist(),
            "meta_info": {"prompt_tokens": num_tokens},
        }


class TestServingClassifyBeamTokenClassifier(CustomTestCase):
    def test_returns_independent_sigmoid_probabilities_for_every_token(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(patch("sglang.srt.models.beam.BeamModel", _TinyBackbone))
        num_labels, vocab_size = 28, 8
        id2label = {
            index: f"{side}/category_{index % 14}"
            for index, side in enumerate(["request"] * 14 + ["response"] * 14)
        }
        config = BeamConfig(
            vocab_size=vocab_size,
            hidden_size=num_labels,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            layer_types=["sliding_attention", "full_attention"],
            mlp_layer_types=["dense", "dense"],
            architectures=["BeamForTokenClassification"],
            problem_type="multi_label_classification",
            id2label=id2label,
        )
        model = BeamForTokenClassification(config).eval()
        # Each token's logits are its table row: an identity head over the embedding.
        logits_table = 3 * torch.randn(
            vocab_size, num_labels, generator=torch.Generator().manual_seed(0)
        )
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(logits_table)
            model.score.weight.copy_(torch.eye(num_labels))
            model.score.bias.zero_()
        tokenizer_manager = _BeamTokenizerManager(model, config)
        serving = OpenAIServingClassify(tokenizer_manager, None)

        token_ids = [5, 0, 7, 5]
        response = asyncio.run(
            serving.handle_request(
                ClassifyRequest(model="reflection/Iris-Content-Guard", input=token_ids),
                None,
            )
        )

        self.assertEqual(tokenizer_manager.requests[0].input_ids, token_ids)
        (item,) = response.data
        logits = logits_table[token_ids]
        # Rows mixing negative and several positive logits tell sigmoid from softmax.
        torch.testing.assert_close(
            torch.tensor(item.probs), torch.sigmoid(logits), rtol=0, atol=0
        )
        self.assertEqual(
            item.label, [id2label[i] for i in logits.argmax(dim=-1).tolist()]
        )
        self.assertEqual(item.num_classes, num_labels)
        self.assertEqual(response.usage.prompt_tokens, len(token_ids))

    def test_beam_token_classification_serves_whole_prompts_without_flags(self):
        spec = resolve_embedding_model_spec(
            ["BeamForTokenClassification"],
            is_embedding_requested=False,
            is_embedding_gemma=False,
        )

        self.assertEqual(spec.task, EmbeddingTask.TOKEN_CLASSIFY)
        self.assertTrue(spec.auto_enable_embedding)
        self.assertFalse(spec.requires_embedding_flag)
        self.assertTrue(spec.safe_disable_radix_cache)
        self.assertTrue(spec.safe_disable_chunked_prefill)
        self.assertEqual(spec.bcg_eligibility, BCGEligibility.STANDARD)

    def test_mixed_beam_declaration_stays_a_generation_model(self):
        mixed = ["BeamForCausalLM", "BeamForTokenClassification"]
        spec = resolve_embedding_model_spec(
            mixed, is_embedding_requested=False, is_embedding_gemma=False
        )

        self.assertEqual(spec.task, EmbeddingTask.NONE)
        self.assertTrue(is_generation_model(mixed))
        self.assertFalse(is_generation_model(["BeamForTokenClassification"]))

    def test_beam_preserves_prefill_graph_backend(self):
        architecture = "BeamForTokenClassification"
        for backend in (Backend.BREAKABLE, Backend.FULL, Backend.DISABLED):
            with self.subTest(backend=backend):
                args = ServerArgs(
                    model_path="dummy",
                    cuda_graph_config=CudaGraphConfig(
                        prefill=PhaseConfig(backend=backend)
                    ),
                )
                args._model_config = SimpleNamespace(
                    embedding_model_spec=resolve_embedding_model_spec(
                        [architecture],
                        is_embedding_requested=False,
                        is_embedding_gemma=False,
                    ),
                    joint_head_config=None,
                    pointer_head=None,
                    is_multimodal=False,
                    hf_config=SimpleNamespace(architectures=[architecture]),
                )
                handle_model_capability_adjustments(args)
                self.assertEqual(
                    resolution_result(args, "cuda_graph_config").prefill.backend,
                    backend,
                )


if __name__ == "__main__":
    unittest.main()
