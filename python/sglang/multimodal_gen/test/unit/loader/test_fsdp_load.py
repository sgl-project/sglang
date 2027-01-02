# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, patch

import pytest
import torch
from safetensors.torch import safe_open, save_file
from torch import nn

from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    pack_rows_into_one_buffer,
)
from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
    BitsAndBytesConfig,
)
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.loader.checkpoints import (
    rank_local as rank_local_checkpoint,
)
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_readers import parallel_safetensors
from sglang.srt.layers.quantization.fp8 import Fp8Config


class _UniformDtypeModel(nn.Module):
    param_names_mapping = {}
    # Every model the FSDP loader accepts declares its custom forward entry
    # points, as BaseDiT and TextEncoder do; none here drive one.
    _fsdp_forward_methods: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()

    def post_load_weights(self) -> None:
        pass


class _MixedDtypeModel(_UniformDtypeModel):
    _fsdp_mixed_dtype_params = True


class _ReplicatedLinearModel(_UniformDtypeModel):
    def __init__(self) -> None:
        super().__init__()
        self.proj = ReplicatedLinear(4, 4, bias=False)


class _TwoLinearModel(_UniformDtypeModel):
    def __init__(self) -> None:
        super().__init__()
        self.first = ReplicatedLinear(4096, 4096, bias=False)
        self.second = ReplicatedLinear(4096, 4096, bias=False)


class _PreprocessedModel(_ReplicatedLinearModel):
    def preprocess_loaded_state_dict(self, weights):
        return weights


class _FirstStageModel(_PreprocessedModel):
    """Keeps block 0 and has no use for `unused` tensors of the checkpoint. It merges
    two weights and computes another one."""

    param_names_mapping = {
        r"^unused\..*$": "",
        r"^layers\.(.*)$": r"blocks.\1",
        r"^first\.weight$": ("proj.weight", 0, 2),
        r"^second\.weight$": ("proj.weight", 1, 2),
    }
    _pp_layers = "blocks"
    _pp_owned = range(1)

    def __init__(self) -> None:
        super().__init__()
        self.doubled = ReplicatedLinear(1 << 14, 1 << 14, bias=False)

    def preprocess_loaded_state_dict(self, weights):
        for name, tensor in weights:
            yield name, tensor * 2 if name == "doubled.weight" else tensor


class _DoublingModel(_PreprocessedModel):
    def preprocess_loaded_state_dict(self, weights):
        return ((name, tensor * 2) for name, tensor in weights)


class _NonzeroModel(_PreprocessedModel):
    def preprocess_loaded_state_dict(self, weights):
        return ((name, tensor) for name, tensor in weights if tensor.any())


class _QuantizableModel(_ReplicatedLinearModel):
    def __init__(self, quant_config=None) -> None:
        super().__init__()


class _TransposedReplicatedLinear(ReplicatedLinear):
    def weight_loader(self, param, loaded_weight):
        super().weight_loader(param, loaded_weight.T)


class _CustomEntrypointModel(_UniformDtypeModel):
    _fsdp_forward_methods = ("refine_prompt_embeds",)

    def refine_prompt_embeds(self) -> None:
        pass


class _MetaBufferModel(_UniformDtypeModel):
    """Mirrors cosmos3: a non-checkpoint buffer stays on meta until
    post_load_weights() rebuilds it."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = ReplicatedLinear(4, 4, bias=False)
        self.register_buffer("inv_freq", torch.empty(2), persistent=False)

    def post_load_weights(self) -> None:
        if self.inv_freq.is_meta:
            device = next(self.parameters()).device
            self.register_buffer(
                "inv_freq", torch.ones(2, device=device), persistent=False
            )


class TestFSDPMixedPrecisionPolicy(unittest.TestCase):
    def test_quant_config_detection_uses_the_runtime_instance(self):
        self.assertTrue(fsdp_load._is_bitsandbytes_quant_config(BitsAndBytesConfig()))
        self.assertFalse(fsdp_load._is_bitsandbytes_quant_config(Fp8Config()))

    def _load_and_capture_policy(
        self,
        model_cls: type[nn.Module],
        *,
        fsdp_inference: bool,
    ):
        with (
            patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
            patch.object(fsdp_load, "init_device_mesh", return_value=object()),
            patch.object(fsdp_load, "shard_model") as shard_model,
            patch.object(
                fsdp_load,
                "safetensors_weights_iterator",
                return_value=iter(()),
            ),
            patch.object(fsdp_load, "load_model_from_full_model_state_dict"),
            patch.object(fsdp_load, "set_mixed_precision_policy") as set_policy,
        ):
            fsdp_load.maybe_load_fsdp_model(
                model_cls=model_cls,
                init_params={},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                fsdp_inference=fsdp_inference,
            )

        state_kwargs = set_policy.call_args.kwargs
        return state_kwargs["mp_policy"], state_kwargs, shard_model

    def test_uniform_dtype_model_uses_requested_fsdp_param_dtype(self):
        policy, state_kwargs, shard_model = self._load_and_capture_policy(
            _UniformDtypeModel,
            fsdp_inference=True,
        )

        self.assertEqual(policy.param_dtype, torch.bfloat16)
        self.assertEqual(policy.reduce_dtype, torch.float32)
        self.assertIsNone(policy.output_dtype)
        self.assertFalse(policy.cast_forward_inputs)
        self.assertEqual(state_kwargs["param_dtype"], torch.bfloat16)
        self.assertIs(shard_model.call_args.kwargs["mp_policy"], policy)

    def test_mixed_dtype_model_preserves_original_fsdp_param_dtypes(self):
        policy, state_kwargs, shard_model = self._load_and_capture_policy(
            _MixedDtypeModel,
            fsdp_inference=True,
        )

        self.assertIsNone(policy.param_dtype)
        self.assertEqual(policy.reduce_dtype, torch.float32)
        self.assertIsNone(policy.output_dtype)
        self.assertFalse(policy.cast_forward_inputs)
        self.assertEqual(state_kwargs["param_dtype"], torch.bfloat16)
        self.assertIs(shard_model.call_args.kwargs["mp_policy"], policy)

    def test_mixed_dtype_opt_in_does_not_change_non_fsdp_policy(self):
        policy, state_kwargs, shard_model = self._load_and_capture_policy(
            _MixedDtypeModel,
            fsdp_inference=False,
        )

        self.assertEqual(policy.param_dtype, torch.bfloat16)
        self.assertEqual(state_kwargs["param_dtype"], torch.bfloat16)
        shard_model.assert_not_called()


class TestFSDPEntrypointRegistration(unittest.TestCase):
    def _load_and_capture_registrations(self, model_cls: type[nn.Module]):
        with (
            patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
            patch.object(fsdp_load, "init_device_mesh", return_value=object()),
            patch.object(fsdp_load, "shard_model"),
            patch.object(
                fsdp_load,
                "safetensors_weights_iterator",
                return_value=iter(()),
            ),
            patch.object(fsdp_load, "load_model_from_full_model_state_dict"),
            patch.object(fsdp_load, "register_fsdp_forward_method") as register,
        ):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=model_cls,
                init_params={},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                fsdp_inference=True,
            )

        return model, register

    def test_declared_entry_points_are_registered(self):
        model, register = self._load_and_capture_registrations(_CustomEntrypointModel)

        register.assert_called_once_with(model, "refine_prompt_embeds")

    def test_model_without_entry_points_registers_nothing(self):
        _, register = self._load_and_capture_registrations(_UniformDtypeModel)

        register.assert_not_called()


class TestOrdinaryWeightLoading(unittest.TestCase):
    def _load_replicated_weight(
        self, device: torch.device, *, allow_device_tensor_assignment: bool = False
    ) -> tuple[torch.nn.Parameter, torch.Tensor]:
        with torch.device("meta"):
            model = _ReplicatedLinearModel()
        checkpoint_weight = torch.arange(
            16, dtype=torch.float32, device=device
        ).reshape(4, 4)

        fsdp_load.load_model_from_full_model_state_dict(
            model,
            iter((("proj.weight", checkpoint_weight),)),
            checkpoint_load_device=device,
            param_dtype=torch.float32,
            strict=True,
            param_names_mapping=fsdp_load.get_param_names_mapping({}),
            allow_device_tensor_assignment=allow_device_tensor_assignment,
        )
        return model.proj.weight, checkpoint_weight

    def _direct_device_iterator_call(
        self,
        model_cls: type[nn.Module],
        packed: bool = True,
        parallel_reader: bool = True,
        fsdp_inference: bool = False,
        **init_params,
    ):
        load_plan = WeightLoadPlan(
            checkpoint_load_device=torch.device("cuda:0"),
            load_full_state_dict_on_device=True,
        )
        with (
            patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
            patch.object(
                rank_local_checkpoint,
                "try_load_rank_local_tp_state_dict",
            ) as rank_local_load,
            patch.object(
                fsdp_load,
                "safetensors_weights_iterator",
                return_value=iter(()),
            ) as weight_iterator,
            patch.object(
                fsdp_load.envs, "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", parallel_reader
            ),
            patch.object(fsdp_load, "BaseDiT", torch.nn.Module),
            patch.object(model_cls, "pack_weights", create=True) as pack_weights,
            patch.object(fsdp_load, "init_device_mesh"),
            patch.object(fsdp_load, "shard_model"),
            patch.object(fsdp_load, "load_model_from_full_model_state_dict"),
            patch.object(fsdp_load, "finalize_loaded_model"),
        ):
            fsdp_load.maybe_load_fsdp_model(
                model_cls=model_cls,
                init_params=init_params,
                weight_dir_list=["model.safetensors"],
                device=torch.device("cuda:0"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=load_plan,
                fsdp_inference=fsdp_inference,
            )

        rank_local_load.assert_not_called()
        self.assertEqual(pack_weights.called, packed)
        weight_iterator.assert_called_once_with(
            ["model.safetensors"],
            key_filter=ANY if packed else None,
            weight_load_plan=load_plan,
            load_group=None,
            target_dtype=ANY,
        )
        return weight_iterator.call_args.kwargs["target_dtype"]

    def test_direct_device_loading_skips_rank_local_cpu_checkpoint(self):
        target_dtype = self._direct_device_iterator_call(_ReplicatedLinearModel)
        self.assertEqual(target_dtype("proj.weight"), torch.bfloat16)
        self.assertIsNone(target_dtype("not.in.the.model"))

    def test_preprocessor_receives_the_checkpoint_dtype(self):
        self.assertIsNone(self._direct_device_iterator_call(_PreprocessedModel))

    def test_weights_are_packed_only_when_the_parallel_reader_keeps_them(self):
        self._direct_device_iterator_call(
            _ReplicatedLinearModel, packed=False, parallel_reader=False
        )
        self._direct_device_iterator_call(
            _QuantizableModel, packed=False, quant_config=Fp8Config()
        )
        self._direct_device_iterator_call(
            _ReplicatedLinearModel, packed=False, fsdp_inference=True
        )

    def _pinned_pool(self, call) -> parallel_safetensors.PinnedPool:
        with (
            patch.object(
                parallel_safetensors.ParallelSafetensorsReader,
                "is_available",
                return_value=True,
            ),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(parallel_safetensors, "load_conversions"),
            patch.object(
                parallel_safetensors, "StreamReader", side_effect=InterruptedError
            ) as reader,
            self.assertRaises(InterruptedError),
        ):
            list(fsdp_load.safetensors_weights_iterator(*call.args, **call.kwargs))
        return reader.call_args.args[1]

    def test_a_load_reads_in_parallel_only_when_that_costs_no_memory(self):
        load_plan = WeightLoadPlan(
            checkpoint_load_device=torch.device("cuda:0"), may_read_in_parallel=True
        )
        computed = ("doubled.weight",)
        names = ("first.weight", "second.weight", "layers.0.weight", "not.in.the.model")
        skipped = ("unused.weight", "layers.1.weight")
        weights = {
            name: torch.ones(size, dtype=torch.bfloat16)
            for name, size in zip(
                computed + names + skipped, (2 << 20, 1 << 19, 1 << 19, 1, 1, 1, 1)
            )
        }
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        file = str(Path(folder.name) / "model.safetensors")
        save_file(weights, file)

        def read(files, key_filter=None, **kwargs):
            return iter([(n, weights[n]) for n in filter(key_filter, weights)])

        for model_cls, reason, in_parallel in (
            (_FirstStageModel, None, True),
            (_FirstStageModel, "it is too small", False),
            # The model is smaller than what the reader allocates ahead.
            (_DoublingModel, None, False),
            (_NonzeroModel, None, False),
        ):
            with (
                self.subTest(model=model_cls.__name__, reason=reason),
                patch.object(fsdp_load.dist, "is_initialized", return_value=True),
                patch.object(fsdp_load.dist, "get_world_size", return_value=2),
                patch.object(fsdp_load, "get_tp_world_size", return_value=1),
                patch.object(fsdp_load.current_platform, "is_mps", return_value=False),
                patch.object(
                    fsdp_load, "reason_for_default_reader", return_value=reason
                ),
                patch.object(
                    rank_local_checkpoint,
                    "try_load_rank_local_tp_state_dict",
                    return_value=None,
                ),
                patch.object(
                    fsdp_load, "safetensors_weights_iterator", side_effect=read
                ) as weight_iterator,
                patch.object(
                    fsdp_load,
                    "load_model_from_full_model_state_dict",
                    side_effect=lambda model, weights, *args, **kwargs: list(weights),
                ) as load_model,
                patch.object(fsdp_load, "finalize_loaded_model"),
            ):
                fsdp_load.maybe_load_fsdp_model(
                    model_cls=model_cls,
                    init_params={},
                    weight_dir_list=[file],
                    device=torch.device("cuda:0"),
                    hsdp_replicate_dim=1,
                    hsdp_shard_dim=1,
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    weight_load_plan=load_plan,
                )
            self.assertEqual(
                load_model.call_args.kwargs["allow_device_tensor_assignment"],
                in_parallel,
            )
            plan = weight_iterator.call_args.kwargs.get("weight_load_plan")
            self.assertEqual(
                plan is not None and plan.weight_reader == "parallel_safetensors",
                in_parallel,
            )
            key_filter = weight_iterator.call_args.kwargs["key_filter"]
            self.assertEqual(key_filter is not None, in_parallel)
            if in_parallel:
                calls = weight_iterator.call_args_list
                self.assertEqual(
                    [
                        tuple(filter(call.kwargs["key_filter"], weights))
                        for call in calls
                    ],
                    [computed, names],
                )
                # The default reader copies 6 MiB, so each pass may pin all that it reads.
                self.assertEqual(
                    [self._pinned_pool(call) for call in calls],
                    [(4, 1 << 20), (2, 1 << 20)],
                )
        with torch.device("meta"):
            model = _FirstStageModel()
        host_copy_bytes = fsdp_load._host_copy_bytes(
            model,
            [file],
            lambda name: name != "second.weight",
            fsdp_load.get_param_names_mapping(model.param_names_mapping),
            None,
        )
        self.assertEqual(host_copy_bytes, 1 << 20)

    def test_copied_weights_allow_the_pinned_memory_that_a_rank_can_use(self):
        """A load without copies keeps what its page tables allow."""
        for size, ranks, host_copy_bytes, chunk_bytes in (
            (32 << 30, 1, 32 << 30, 8 << 20),
            (32 << 30, 4, 32 << 30, 4 << 20),
            (160 << 30, 4, 0, 8 << 20),
        ):
            room = parallel_safetensors.pinned_bytes_to_spare(
                [parallel_safetensors.StreamTensor("a", torch.uint8, [size], 0, size)],
                [parallel_safetensors.FileRange(0, 0, 0, size)],
                ranks,
                host_copy_bytes,
            )
            self.assertEqual(
                parallel_safetensors.plan_pinned_pool(room), (8, chunk_bytes)
            )

    def _load_two_linears(self, device: torch.device) -> _TwoLinearModel:
        weight = torch.ones(4096, 4096, dtype=torch.bfloat16)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        file = str(Path(folder.name) / "model.safetensors")
        save_file({"first.weight": weight, "second.weight": weight + 1}, file)
        with (
            patch.object(fsdp_load.envs, "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", True),
            patch.object(rank_local_checkpoint, "get_tp_world_size", return_value=1),
        ):
            return fsdp_load.maybe_load_fsdp_model(
                model_cls=_TwoLinearModel,
                init_params={},
                weight_dir_list=[file],
                device=device,
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                weight_load_plan=WeightLoadPlan(
                    checkpoint_load_device=device,
                    load_full_state_dict_on_device=device.type == "cuda",
                ),
            )

    def test_an_offloaded_model_loads_while_the_parallel_reader_is_on(self):
        with patch.object(torch.cuda.memory, "is_initialized", return_value=True):
            model = self._load_two_linears(torch.device("cpu"))
        self.assertEqual(model.second.weight[0, 0], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_a_weight_that_leaves_the_gpu_frees_its_memory(self):
        """The other weight stays, like the first blocks of an offloaded model."""
        device = torch.device("cuda:0")
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(device)
        model = self._load_two_linears(device)
        self.assertEqual(model.second.weight.device, device)
        model.first.to("cpu")
        torch.cuda.empty_cache()
        self.assertLess(
            torch.cuda.memory_reserved(device) - before,
            model.second.weight.nbytes + (8 << 20),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_merged_weights_do_not_pile_up_the_memory_of_their_parts(self):
        device = torch.device("cuda:0")
        part_bytes = 32 << 20

        def merged(count):
            parts = [
                torch.zeros(part_bytes, dtype=torch.uint8, device=device)
                for _ in range(2 * count)
            ]
            while parts:
                yield str(len(parts)), torch.cat([parts.pop(), parts.pop()])

        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        with patch.object(fsdp_load, "_UNUSED_BYTES", 2 * part_bytes):
            loaded = list(
                fsdp_load._returning_unused_memory(merged(8), 16 * part_bytes, device)
            )
        self.assertLessEqual(
            torch.cuda.max_memory_reserved(device) - before,
            20 * part_bytes,
            len(loaded),
        )

    def test_tp1_unquantized_linear_adopts_cpu_checkpoint_storage(self):
        model_weight, checkpoint_weight = self._load_replicated_weight(
            torch.device("cpu")
        )

        self.assertEqual(model_weight.data_ptr(), checkpoint_weight.data_ptr())
        torch.testing.assert_close(model_weight, checkpoint_weight)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_ordinary_cuda_loading_preserves_materialization_path(self):
        model_weight, checkpoint_weight = self._load_replicated_weight(
            torch.device("cuda:0")
        )

        self.assertNotEqual(model_weight.data_ptr(), checkpoint_weight.data_ptr())
        torch.testing.assert_close(model_weight, checkpoint_weight)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_direct_cuda_loading_adopts_checkpoint_storage(self):
        model_weight, checkpoint_weight = self._load_replicated_weight(
            torch.device("cuda:0"), allow_device_tensor_assignment=True
        )

        self.assertEqual(model_weight.data_ptr(), checkpoint_weight.data_ptr())
        torch.testing.assert_close(model_weight, checkpoint_weight)

    def test_zero_copy_assignment_rejects_incompatible_layout_or_tp_weights(self):
        with torch.device("meta"):
            model = _ReplicatedLinearModel()
        param = model.proj.weight
        tensor = torch.empty(4, 4)

        self.assertFalse(
            fsdp_load._can_assign_tensor_without_copy(
                param, tensor.as_strided((4, 4), (1, 4)), param
            )
        )

        tp_owner = ColumnParallelLinear.__new__(ColumnParallelLinear)
        nn.Module.__init__(tp_owner)
        tp_owner.quant_method = UnquantizedLinearMethod()
        tp_owner.tp_size = 1
        tp_param = nn.Parameter(tensor)
        tp_param.weight_loader = tp_owner.weight_loader
        tp_owner.tp_size = 2
        self.assertFalse(
            fsdp_load._can_assign_tensor_without_copy(tp_param, tensor, tp_param)
        )

    def test_an_embedding_adopts_its_tensor_unless_its_vocabulary_is_padded(self):
        tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        for vocab_size, adopts in ((64, True), (60, False)):
            embedding = VocabParallelEmbedding(vocab_size, 4, tp_group=tp_group)
            weight = torch.empty(embedding.weight.shape)
            with self.subTest(vocab_size=vocab_size):
                self.assertEqual(
                    fsdp_load._can_assign_tensor_without_copy(
                        embedding.weight, weight, embedding.weight
                    ),
                    adopts,
                )

    def test_custom_linear_loader_is_not_bypassed(self):
        """Storage adoption must preserve a subclass's checkpoint transformation."""
        devices = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with torch.device("meta"):
                model = _UniformDtypeModel()
                model.proj = _TransposedReplicatedLinear(4, 4, bias=False)
            checkpoint_weight = torch.arange(
                16, dtype=torch.float32, device=device
            ).reshape(4, 4)
            fsdp_load.load_model_from_full_model_state_dict(
                model,
                iter((("proj.weight", checkpoint_weight),)),
                checkpoint_load_device=torch.device(device),
                param_dtype=torch.float32,
                strict=True,
                param_names_mapping=fsdp_load.get_param_names_mapping({}),
                allow_device_tensor_assignment=True,
            )
            torch.testing.assert_close(
                model.proj.weight, checkpoint_weight.T, rtol=0, atol=0
            )

    def test_a_copied_weight_frees_its_checkpoint_tensor(self):
        """Or the model would be in memory twice when its weights are on the GPU."""
        sources = []
        alive = []

        def weights():
            for name in ("a", "b", "c"):
                weight = torch.ones(4, 4)
                sources.append(weakref.ref(weight))
                yield f"{name}.weight", weight

        class CopiedLinear(_TransposedReplicatedLinear):
            def weight_loader(self, param, loaded_weight):
                alive.append(sum(source() is not None for source in sources))
                super().weight_loader(param, loaded_weight)

        with torch.device("meta"):
            model = _UniformDtypeModel()
            for name in ("a", "b", "c"):
                setattr(model, name, CopiedLinear(4, 4, bias=False))
        fsdp_load.load_model_from_full_model_state_dict(
            model,
            weights(),
            checkpoint_load_device=torch.device("cpu"),
            param_dtype=torch.float32,
            strict=True,
            param_names_mapping=fsdp_load.get_param_names_mapping({}),
        )
        self.assertEqual(alive, [3, 2, 1])


class TestDeviceTensorCastAsRead(unittest.TestCase):
    """A checkpoint read onto a device in a wider dtype than the model runs."""

    def test_each_source_tensor_is_released_before_the_next_is_read(self):
        # meta tensors stand in for a device: no data, but not on the host
        meta_sd = {
            name: torch.empty(4, dtype=torch.bfloat16, device="meta")
            for name in ("a", "b", "c")
        }
        sources: list[weakref.ref] = []
        alive_after_each: list[int] = []

        def read():
            for name in meta_sd:
                tensor = torch.empty(4, dtype=torch.float32, device="meta")
                sources.append(weakref.ref(tensor))
                yield name, tensor
                del tensor
                alive_after_each.append(sum(ref() is not None for ref in sources))

        state_dict, _ = fsdp_load.hf_to_custom_state_dict(
            read(),
            fsdp_load.get_param_names_mapping({}),
            cast=fsdp_load._cast_device_tensor_as_read(meta_sd),
        )

        self.assertEqual(alive_after_each, [0, 0, 0])
        self.assertEqual(
            {tensor.dtype for tensor in state_dict.values()}, {torch.bfloat16}
        )

    def test_weights_of_one_buffer_are_packed_before_the_next_is_read(self):
        with torch.device("meta"):
            model = nn.ModuleDict(
                {name: ReplicatedLinear(4, 4, bias=False) for name in "koqv"}
            )
        pack_rows_into_one_buffer([model[name].weight for name in "qkv"])
        held: list[bool] = []

        def read():
            memory = []
            for name in model:
                # a view of untyped memory, as the parallel reader yields it
                data = torch.empty(64, dtype=torch.uint8, device="meta")
                memory.append(weakref.ref(data.untyped_storage()))
                yield f"{name}.weight", data.view(torch.float32).view(4, 4)
                del data
            held.extend(ref() is not None for ref in memory)

        def load():
            fsdp_load.load_model_from_full_model_state_dict(
                model,
                read(),
                checkpoint_load_device=torch.device("meta"),
                param_dtype=torch.float32,
                strict=True,
                param_names_mapping=fsdp_load.get_param_names_mapping({}),
                allow_device_tensor_assignment=True,
            )
            return [
                (weight.storage_offset(), weight.untyped_storage().nbytes())
                for weight in model.parameters()
            ]

        self.assertEqual(load(), [(16, 192), (0, 64), (0, 192), (32, 192)])
        self.assertEqual(held, [False, True, False, False])
        # A rank that lacks the memory reads on, as its load group waits for it.
        with patch.object(
            fsdp_load, "pack_rows_into_one_buffer", side_effect=torch.OutOfMemoryError
        ):
            self.assertEqual(load(), [(0, 64)] * 4)

    def test_a_copied_source_is_released_before_the_next_copy(self):
        sources: list[weakref.ref] = []
        alive_at_each_copy: list[int] = []

        def copy_weight(param, loaded_weight):
            alive_at_each_copy.append(sum(ref() is not None for ref in sources))
            param.data.copy_(loaded_weight)

        model = _UniformDtypeModel()
        for name in ("a", "b", "c"):
            param = nn.Parameter(torch.empty(4, device="meta"))
            param.weight_loader = copy_weight
            model.register_parameter(name, param)

        def read():
            for index, name in enumerate(("a", "b", "c")):
                tensor = torch.full((4,), float(index))
                sources.append(weakref.ref(tensor))
                yield name, tensor

        fsdp_load.load_model_from_full_model_state_dict(
            model,
            read(),
            checkpoint_load_device=torch.device("cpu"),
            param_dtype=torch.float32,
            strict=True,
            param_names_mapping=fsdp_load.get_param_names_mapping({}),
        )

        self.assertEqual(alive_at_each_copy, [3, 2, 1])
        self.assertEqual([param[0].item() for param in model.parameters()], [0, 1, 2])

    def test_host_quantized_and_unknown_tensors_are_left_alone(self):
        cast = fsdp_load._cast_device_tensor_as_read(
            {
                "host": torch.empty(4, dtype=torch.bfloat16, device="meta"),
                "fp8": torch.empty(4, dtype=torch.float8_e4m3fn, device="meta"),
                "index": torch.empty(4, dtype=torch.int64, device="meta"),
            }
        )
        host = torch.empty(4, dtype=torch.float32)
        fp8 = torch.empty(4, dtype=torch.float32, device="meta")
        index = torch.empty(4, dtype=torch.float32, device="meta")
        unknown = torch.empty(4, dtype=torch.float32, device="meta")

        self.assertIs(cast("host", host), host)
        self.assertIs(cast("fp8", fp8), fp8)
        self.assertIs(cast("index", index), index)
        self.assertIs(cast("unknown", unknown), unknown)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_direct_cuda_load_peaks_below_the_checkpoint_size(self):
        count, width = 8, 1024
        with torch.device("meta"):
            model = _UniformDtypeModel()
            for index in range(count):
                setattr(
                    model,
                    f"proj{index}",
                    ReplicatedLinear(width, width, bias=False).to(torch.bfloat16),
                )
        device = torch.device("cuda:0")
        generator = torch.Generator().manual_seed(0)
        weights = [torch.randn(width, width, generator=generator) for _ in range(count)]
        checkpoint_bytes = sum(weight.numel() * 4 for weight in weights)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        fsdp_load.load_model_from_full_model_state_dict(
            model,
            (
                (f"proj{index}.weight", weight.to(device))
                for index, weight in enumerate(weights)
            ),
            checkpoint_load_device=device,
            param_dtype=torch.bfloat16,
            strict=True,
            param_names_mapping=fsdp_load.get_param_names_mapping({}),
            allow_device_tensor_assignment=True,
        )
        peak = torch.cuda.max_memory_allocated(device) - before

        # bf16 model (half the checkpoint) plus one fp32 tensor in flight
        self.assertLess(peak, checkpoint_bytes)
        for index, weight in enumerate(weights):
            torch.testing.assert_close(
                getattr(model, f"proj{index}").weight.cpu(),
                weight.to(torch.bfloat16),
                rtol=0,
                atol=0,
            )


class TestDevicePostprocessMove(unittest.TestCase):
    def test_postprocess_move_preserves_meta_buffers_for_post_load_weights(self):
        # The pre-postprocess device move must not copy buffers that are
        # still on meta awaiting post_load_weights() (cosmos3's RoPE inv_freq).
        load_plan = WeightLoadPlan(
            checkpoint_load_device=torch.device("cpu"),
            weight_postprocess_device=torch.device("cpu"),
        )
        checkpoint_weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)

        with patch.object(fsdp_load.current_platform, "is_mps", return_value=False):
            model = fsdp_load.maybe_load_fsdp_model(
                model_cls=_MetaBufferModel,
                init_params={},
                weight_dir_list=[],
                device=torch.device("cpu"),
                hsdp_replicate_dim=1,
                hsdp_shard_dim=1,
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                weight_load_plan=load_plan,
                weights_iterator=iter((("proj.weight", checkpoint_weight),)),
            )

        self.assertFalse(model.inv_freq.is_meta)
        torch.testing.assert_close(model.inv_freq, torch.ones(2))
        torch.testing.assert_close(model.proj.weight, checkpoint_weight)


class TestRankLocalSafetensorsRead(unittest.TestCase):
    def _source(
        self,
        file_path: str,
        param_name: str,
        shape: tuple[int, ...],
        merge_index: int | None = None,
        num_params_to_merge: int | None = None,
    ) -> rank_local_checkpoint.SafetensorsSource:
        return rank_local_checkpoint.SafetensorsSource(
            file_path=file_path,
            param_name=param_name,
            shape=shape,
            dtype="BF16",
            merge_index=merge_index,
            num_params_to_merge=num_params_to_merge,
        )

    def test_reads_rank_local_slice(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            weight = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
            save_file({"weight": weight}, file_path)

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                tensor = rank_local_checkpoint.read_rank_local_tensor(
                    [self._source(file_path, "weight", (6, 4))],
                    {file_path: handle},
                    local_shape=(2, 4),
                    global_offset=(2, 0),
                )

            torch.testing.assert_close(tensor, weight[2:4])

    def test_reads_rank_local_slice_across_merged_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            first = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
            second = torch.arange(12, 24, dtype=torch.bfloat16).reshape(3, 4)
            save_file({"first": first, "second": second}, file_path)
            sources = [
                self._source(file_path, "first", (3, 4), 0, 2),
                self._source(file_path, "second", (3, 4), 1, 2),
            ]

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                tensor = rank_local_checkpoint.read_rank_local_tensor(
                    sources,
                    {file_path: handle},
                    local_shape=(4, 4),
                    global_offset=(1, 0),
                )

            torch.testing.assert_close(tensor, torch.cat((first, second))[1:5])

    def test_applies_layout_transform_before_rank_local_slice(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            grouped_qkv = torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)
            save_file({"weight": grouped_qkv}, file_path)

            def reorder_qkv(weight: torch.Tensor) -> torch.Tensor:
                grouped = weight.view(2, 3, 2)
                return grouped.permute(1, 0, 2).reshape(6, 2)

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                tensor = rank_local_checkpoint.read_fsdp_rank_local_tensor(
                    [self._source(file_path, "weight", (6, 2))],
                    {file_path: handle},
                    global_shape=(6, 2),
                    local_shape=(2, 2),
                    global_offset=(2, 0),
                    transform=reorder_qkv,
                )

            expected = reorder_qkv(grouped_qkv)[2:4]
            torch.testing.assert_close(tensor, expected)
            self.assertEqual(tensor.untyped_storage().nbytes(), expected.nbytes)

    def test_reads_zero_sized_rank_local_shard(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            weight = torch.ones((1, 4), dtype=torch.bfloat16)
            save_file({"weight": weight}, file_path)

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                tensor = rank_local_checkpoint.read_rank_local_tensor(
                    [self._source(file_path, "weight", (1, 4))],
                    {file_path: handle},
                    local_shape=(0, 4),
                    global_offset=(1, 0),
                )

            self.assertEqual(tensor.shape, (0, 4))
            self.assertEqual(tensor.dtype, torch.bfloat16)
            self.assertEqual(tensor.numel(), 0)

    def test_reads_tp_local_merged_column_slice_per_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            first = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
            second = torch.arange(16, 32, dtype=torch.bfloat16).reshape(4, 4)
            save_file({"first": first, "second": second}, file_path)
            sources = [
                self._source(file_path, "first", (4, 4), 0, 2),
                self._source(file_path, "second", (4, 4), 1, 2),
            ]

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                tensor = rank_local_checkpoint.read_tp_local_tensor(
                    sources,
                    {file_path: handle},
                    shard_dim=0,
                    tp_rank=1,
                    tp_size=2,
                )

            expected = torch.cat((first[2:4], second[2:4]))
            torch.testing.assert_close(tensor, expected)
            self.assertEqual(
                rank_local_checkpoint.tp_local_shape(sources, 0, 2), (4, 4)
            )

    def test_reads_tp_local_fused_merged_column_per_logical_matrix(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            q = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
            k = torch.arange(16, 32, dtype=torch.bfloat16).reshape(4, 4)
            v = torch.arange(32, 48, dtype=torch.bfloat16).reshape(4, 4)
            fused = torch.cat((q, k, v), dim=0)
            save_file({"qkv": fused}, file_path)
            sources = [self._source(file_path, "qkv", (12, 4))]

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                naive = rank_local_checkpoint.read_tp_local_tensor(
                    sources,
                    {file_path: handle},
                    shard_dim=0,
                    tp_rank=0,
                    tp_size=2,
                )
                rank0 = rank_local_checkpoint.read_tp_local_tensor(
                    sources,
                    {file_path: handle},
                    shard_dim=0,
                    tp_rank=0,
                    tp_size=2,
                    shard_sizes=[4, 4, 4],
                )
                rank1 = rank_local_checkpoint.read_tp_local_tensor(
                    sources,
                    {file_path: handle},
                    shard_dim=0,
                    tp_rank=1,
                    tp_size=2,
                    shard_sizes=[4, 4, 4],
                )

            torch.testing.assert_close(naive, fused[:6])
            torch.testing.assert_close(rank0, torch.cat((q[:2], k[:2], v[:2])))
            torch.testing.assert_close(rank1, torch.cat((q[2:], k[2:], v[2:])))
            self.assertFalse(torch.equal(rank0, naive))

    def test_reads_tp_local_merged_row_slice(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            first = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
            second = torch.arange(16, 32, dtype=torch.bfloat16).reshape(4, 4)
            save_file({"first": first, "second": second}, file_path)
            sources = [
                self._source(file_path, "first", (4, 4), 0, 2),
                self._source(file_path, "second", (4, 4), 1, 2),
            ]

            with safe_open(file_path, framework="pt", device="cpu") as handle:
                tensor = rank_local_checkpoint.read_tp_local_tensor(
                    sources,
                    {file_path: handle},
                    shard_dim=1,
                    tp_rank=1,
                    tp_size=2,
                )
                segmented = rank_local_checkpoint.read_tp_local_tensor(
                    sources,
                    {file_path: handle},
                    shard_dim=1,
                    tp_rank=1,
                    tp_size=2,
                    shard_sizes=[2, 2],
                )

            expected = torch.cat((first[:, 2:4], second[:, 2:4]))
            torch.testing.assert_close(tensor, expected)
            torch.testing.assert_close(segmented, torch.cat((first, second))[:, [1, 3]])
            self.assertEqual(
                rank_local_checkpoint.tp_local_shape(sources, 1, 2), (8, 2)
            )

    @pytest.mark.usefixtures("single_process_model_parallel")
    def test_rank_local_row_segments_reach_final_parameters(self):
        weight = torch.arange(96, dtype=torch.bfloat16).reshape(4, 24)
        bias = torch.arange(4, dtype=torch.bfloat16)
        mapping = fsdp_load.get_param_names_mapping({})
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = str(Path(temp_dir) / "model.safetensors")
            save_file({"proj.weight": weight, "proj.bias": bias}, file_path)
            for tp_size in (2, 4):
                for rank in range(tp_size):
                    with (
                        self.subTest(tp_size=tp_size, rank=rank),
                        patch.object(
                            rank_local_checkpoint,
                            "get_tp_world_size",
                            return_value=tp_size,
                        ),
                        patch.object(
                            rank_local_checkpoint, "get_tp_rank", return_value=rank
                        ),
                    ):
                        with torch.device("meta"):
                            model = _UniformDtypeModel()
                            model.proj = RowParallelLinear(
                                24,
                                4,
                                input_sizes=[8, 16],
                                params_dtype=torch.bfloat16,
                                tp_group=SimpleNamespace(
                                    world_size=tp_size, rank_in_group=rank
                                ),
                            )
                        state = rank_local_checkpoint.try_load_rank_local_tp_state_dict(
                            model, [file_path], mapping
                        )
                        self.assertIsNotNone(state)
                        fsdp_load.load_model_from_full_model_state_dict(
                            model,
                            iter(()),
                            checkpoint_load_device=torch.device("cpu"),
                            param_dtype=torch.bfloat16,
                            strict=True,
                            preconverted_state_dict=state,
                        )
                        expected = torch.cat(
                            [
                                part.chunk(tp_size, dim=1)[rank]
                                for part in weight.split([8, 16], dim=1)
                            ],
                            dim=1,
                        )
                        torch.testing.assert_close(
                            model.proj.weight, expected, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            model.proj.bias, bias, rtol=0, atol=0
                        )
