import logging
import os
from abc import ABC
from typing import TYPE_CHECKING, Callable, Generator, List, Optional, Sequence
from weakref import WeakValueDictionary

import msgspec
import torch
from torch.func import functional_call

from sglang.srt.distributed.naive_distributed import (
    NaiveDistributed,
    get_naive_distributed,
    set_naive_distributed,
)
from sglang.srt.layers.host_shared_memory import (
    HostSharedMemoryManager,
    get_host_shared_memory_manager,
    set_host_shared_memory_manager,
)
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_stream,
)
from sglang.srt.utils import MultiprocessingSerializer, is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)

_SubmoduleAccessor = Callable[[torch.nn.Module], torch.nn.Module]
_WhitelistParamNamesCreator = Callable[[torch.nn.Module], List[str]]


class OffloaderContext(msgspec.Struct, frozen=True):
    """Runner-local information passed to a plugin's weight-placement factory."""

    device: str
    gpu_id: int
    tp_rank: int
    model_config: "ModelConfig"
    is_draft_worker: bool


class BaseOffloader(ABC):
    """One weight-placement policy per runner.

    Draft runners call ``wrap_modules`` but not either post-load method.
    """

    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        """Wrap one ``make_layers`` stack; either accessor may be ``None``."""
        return list(all_modules_generator)

    def post_init(self):
        pass

    def post_load_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """Finalize target weight placement before memory sizing and capture."""
        return model

    @property
    def forbid_copy_engine_usage(self):
        return False


class NoopOffloader(BaseOffloader):
    pass


# The active construction-time policy used by make_layers. Runners retain their
# own instances so creating a draft runner does not replace the target's policy.
_instance: Optional[BaseOffloader] = NoopOffloader()
_live_offloaders: WeakValueDictionary[int, BaseOffloader] = WeakValueDictionary()
_offloader_factory: Optional[Callable[[OffloaderContext], Optional[BaseOffloader]]] = (
    None
)


def register_offloader_factory(
    factory: Callable[[OffloaderContext], Optional[BaseOffloader]],
) -> None:
    """Register one factory during general plugin loading in each process.

    Re-registering the same callable is harmless; a different factory raises.
    The factory creates a fresh offloader for each runner, or returns ``None``
    to retain native selection for that runner. Read resolved configuration
    through RuntimeContext; ``context`` carries the runner-specific fields.
    """
    global _offloader_factory
    if not callable(factory):
        raise TypeError("The offloader factory must be callable")
    if _offloader_factory is not None and _offloader_factory is not factory:
        raise RuntimeError("A different offloader factory is already registered")
    _offloader_factory = factory


def get_offloader():
    assert _instance is not None
    return _instance


def set_offloader(instance: BaseOffloader):
    global _instance
    _instance = instance
    _live_offloaders[id(instance)] = instance


def finalize_weight_placement(
    *, offloader: BaseOffloader, model: torch.nn.Module
) -> torch.nn.Module:
    offloader.post_init()
    placed_model = offloader.post_load_model(model)
    if not isinstance(placed_model, torch.nn.Module):
        raise TypeError("BaseOffloader.post_load_model must return a torch.nn.Module")
    return placed_model


def forbid_copy_engine_usage() -> bool:
    """Honor every live runner's restriction on the shared copy engine.

    A draft runner replacing the construction-time global must not discard a
    target offloader's restriction: its asynchronous copies can still be in
    flight. Weak references avoid keeping retired runners' placement state alive.
    """
    return any(policy.forbid_copy_engine_usage for policy in _live_offloaders.values())


def create_offloader(context: Optional[OffloaderContext] = None) -> BaseOffloader:
    if _offloader_factory is not None:
        if context is None:
            raise ValueError("A registered offloader factory requires OffloaderContext")
        offloader = _offloader_factory(context)
        if offloader is not None:
            if not isinstance(offloader, BaseOffloader):
                raise TypeError(
                    "The offloader factory must return BaseOffloader or None"
                )
            if (
                get_exec().offload.cpu_offload_gb > 0
                or get_exec().offload.offload_group_size > 0
            ):
                raise ValueError(
                    "A plugin offloader cannot be combined with --cpu-offload-gb "
                    "or --offload-group-size"
                )
            if get_model().is_startup_weight_load_overlap:
                raise ValueError(
                    "A plugin offloader cannot be combined with "
                    "--startup-weight-load-mode=overlap"
                )
            return offloader
    if get_exec().offload.cpu_offload_gb > 0:
        return OffloaderV1(
            cpu_offload_max_bytes=int(get_exec().offload.cpu_offload_gb * 1024**3)
        )
    if get_exec().offload.offload_group_size > 0:
        assert get_exec().offload.cpu_offload_gb == 0, (
            "V2 offload does not support cpu_offload_gb yet"
        )
        return OffloaderV2(
            group_size=get_exec().offload.offload_group_size,
            num_in_group=get_exec().offload.offload_num_in_group,
            prefetch_step=get_exec().offload.offload_prefetch_step,
            mode=get_exec().offload.offload_mode,
        )
    return NoopOffloader()


def _unmapped_state_items(items):
    return (
        (name, value)
        for name, value in items
        if not getattr(value, "_sglang_host_mapped", False)
    )


def _get_offloaded_device_state(items, device: torch.device):
    transferred = {}
    device_state = {}
    for name, value in items:
        key = id(value)
        if key not in transferred:
            transferred[key] = value.detach().to(device, non_blocking=True)
        device_state[name] = transferred[key]
    return device_state


def _get_resident_parameter_ids(module: torch.nn.Module):
    # functional_call only replaces registered parameters and buffers, so cached
    # tensors held as ordinary attributes need their backing weights to stay put.
    resident = set()
    cached_storages = set()
    for owner in module.modules():
        for value in vars(owner).values():
            if (
                isinstance(value, torch.Tensor)
                and not isinstance(value, torch.nn.Parameter)
                and not value.is_meta
                and value.numel() > 0
            ):
                cached_storages.add((value.device, value.untyped_storage().data_ptr()))
        # MLA post_load_weights derives w_kc/w_vc from kv_b_proj weights on
        # their current device. These attributes already exist before loading.
        projection = getattr(owner, "kv_b_proj", None)
        if (
            isinstance(projection, torch.nn.Module)
            and hasattr(owner, "w_kc")
            and hasattr(owner, "w_vc")
        ):
            resident.update(id(parameter) for parameter in projection.parameters())
        # DSA indexer runs as an eager break in breakable prefill CUDA graph.
        # Keep its parameters resident on device across replay outside functional_call.
        indexer = getattr(owner, "indexer", None)
        if isinstance(indexer, torch.nn.Module):
            resident.update(id(parameter) for parameter in indexer.parameters())
    for parameter in module.parameters():
        if (
            not parameter.is_meta
            and parameter.numel() > 0
            and (parameter.device, parameter.untyped_storage().data_ptr())
            in cached_storages
        ):
            resident.add(id(parameter))
    return resident


class OffloaderV1(BaseOffloader):
    def __init__(self, cpu_offload_max_bytes: int):
        self._cpu_offload_bytes = 0
        self._cpu_offload_max_bytes = cpu_offload_max_bytes

    def reserve_expert_layers(
        self,
        *,
        layer_ids: list[int],
        allocation_bytes: Sequence[int],
        available_bytes: int,
    ) -> frozenset[int]:
        """Reserve whole packed expert layers before their device allocation."""
        if (
            not allocation_bytes
            or any(size <= 0 for size in allocation_bytes)
            or not layer_ids
            or len(set(layer_ids)) != len(layer_ids)
        ):
            raise ValueError(
                "Expected distinct routed layers and positive packed sizes"
            )
        layer_bytes = sum(allocation_bytes)
        remaining = self._cpu_offload_max_bytes - self._cpu_offload_bytes
        count = min(len(layer_ids), remaining // layer_bytes)
        if count < 1:
            raise ValueError(
                f"--cpu-offload-gb must cover at least one routed layer "
                f"({layer_bytes / 2**30:.2f} GiB)."
            )
        # PyTorch rounds each pinned allocation up to a power of two by default.
        layer_pinned_bytes = sum(
            1 << (size - 1).bit_length() for size in allocation_bytes
        )
        pinned_bytes = count * layer_pinned_bytes
        packed_bytes = count * layer_bytes
        if pinned_bytes > available_bytes:
            raise RuntimeError(
                f"Host-backed experts with {packed_bytes / 2**30:.2f} GiB of weights "
                f"may need {pinned_bytes / 2**30:.2f} GiB of pinned memory, "
                f"only {available_bytes / 2**30:.2f} GiB available."
            )
        self._cpu_offload_bytes += packed_bytes
        logger.info(
            "Expert offload budget used %.2f GiB, estimated pinned memory %.2f GiB",
            packed_bytes / 2**30,
            pinned_bytes / 2**30,
        )
        # Spread the host reads across the stack using the midpoint of each bin.
        return frozenset(
            layer_ids[(2 * i + 1) * len(layer_ids) // (2 * count)] for i in range(count)
        )

    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        return [self.maybe_offload_to_cpu(module) for module in all_modules_generator]

    def maybe_offload_to_cpu(self, module: torch.nn.Module) -> torch.nn.Module:
        if self._cpu_offload_bytes >= self._cpu_offload_max_bytes:
            return module

        parameters = [
            p
            for p in module.parameters()
            if not getattr(p, "_sglang_host_mapped", False)
        ]
        if not parameters:
            return module

        device = parameters[0].device

        if device == torch.device("cpu"):
            return module

        pin_memory = is_pin_memory_available()
        # offload parameters to CPU
        # use pin_memory if possible, which helps cudagraph capture speed
        offloaded_parameters = False
        resident_parameter_ids = _get_resident_parameter_ids(module)
        for p in parameters:
            if id(p) in resident_parameter_ids:
                continue
            if self._cpu_offload_bytes >= self._cpu_offload_max_bytes:
                # we use per-parameter offloading
                # one module might have some parameters offloaded and some not
                break

            # `torch.empty_like` does not support `pin_memory` argument
            cpu_data = torch.empty_strided(
                size=p.data.size(),
                stride=p.data.stride(),
                dtype=p.data.dtype,
                layout=p.data.layout,
                device="cpu",
                pin_memory=pin_memory,
            )
            cpu_data.copy_(p.data)
            p.data = cpu_data
            self._cpu_offload_bytes += p.data.numel() * p.data.element_size()
            offloaded_parameters = True

        if offloaded_parameters:
            original_forward = module.forward
            select_items = (
                _unmapped_state_items
                if any(
                    getattr(value, "_sglang_host_mapped", False)
                    for value in module.state_dict(keep_vars=True).values()
                )
                else iter
            )

            def forward(*args, **kwargs):
                module.forward = original_forward
                items = module.state_dict(keep_vars=True).items()
                device_state = _get_offloaded_device_state(select_items(items), device)
                output = functional_call(module, device_state, args=args, kwargs=kwargs)
                module.forward = forward
                return output

            module.forward = forward

        return module


class OffloaderV2(BaseOffloader):
    def __init__(
        self,
        group_size: int,
        num_in_group: int,
        prefetch_step: int,
        mode: str,
    ):
        parallel = get_parallel()
        dp_rank, num_dp_ranks = parallel.dp_rank, parallel.num_dp_ranks
        self.group_size = group_size
        self.num_in_group = num_in_group
        self.prefetch_step = prefetch_step
        self.mode = mode

        run_id = os.environ["SGLANG_RUN_ID"]

        # Temporarily init inside Offloader, can move if other modules also need this
        if self.mode in {"sharded_gpu", "shm_cpu"}:
            assert get_parallel().tp_size == 1, "not yet support tp_size!=1"
            set_naive_distributed(
                NaiveDistributed(
                    rank=dp_rank,
                    world_size=num_dp_ranks,
                    rendezvous=f"/tmp/{run_id}",
                )
            )
        if self.mode in {"shm_cpu"}:
            set_host_shared_memory_manager(
                HostSharedMemoryManager(
                    base_name=run_id,
                )
            )

        self.offloaders = []

    def wrap_modules(
        self,
        all_modules_generator: Generator[torch.nn.Module, None, None],
        submodule_accessor: Optional[_SubmoduleAccessor] = None,
        whitelist_param_names_creator: Optional[_WhitelistParamNamesCreator] = None,
    ):
        assert len(self.offloaders) == 0, "should only call wrap_modules once"

        # The offloader's async prefetch/offload copies run on their own
        # stream — sharing the models' "alt" overlap stream would serialize
        # unrelated copy and compute work.
        alt_stream = get_stream("offload")

        all_modules = []
        offload_submodules = []
        for module_index, module in enumerate(all_modules_generator):
            all_modules.append(module)
            if module_index % self.group_size >= self.group_size - self.num_in_group:
                submodule = submodule_accessor(module)
                whitelist_param_names = whitelist_param_names_creator(submodule)
                logger.info(
                    f"[offloader] offload {module_index=} submodule={type(submodule)} params={whitelist_param_names} memory_allocated={torch.cuda.memory_allocated()}"
                )
                offload_submodules.append(submodule)
                self.offloaders.append(
                    _ModuleOffloader(
                        mode=self.mode,
                        module=submodule,
                        alt_stream=alt_stream,
                        whitelist_param_names=whitelist_param_names,
                        resident_parameter_ids=_get_resident_parameter_ids(module),
                    )
                )

        for index, module in enumerate(offload_submodules):
            _hook_module_forward_for_offloader(
                index=index,
                module=module,
                offloaders=self.offloaders,
                prefetch_step=self.prefetch_step,
            )

        return all_modules

    def post_init(self):
        for offloader in self.offloaders:
            offloader.post_init()

        for i in range(self.prefetch_step):
            self.offloaders[i].start_onload()

    @property
    def forbid_copy_engine_usage(self):
        return self.mode == "cpu"


def _hook_module_forward_for_offloader(index, module, offloaders, prefetch_step):
    def _on_forward_end():
        offloaders[(index + prefetch_step) % len(offloaders)].start_onload()
        offloaders[index].offload()

    _hook_module_forward_raw(
        module,
        on_forward_end=_on_forward_end,
        get_parameter_and_buffer_dicts=lambda: offloaders[
            index
        ].wait_and_get_device_tensors(),
    )


def _hook_module_forward_raw(module, on_forward_end, get_parameter_and_buffer_dicts):
    original_forward = module.forward

    def forward(*args, **kwargs):
        module.forward = original_forward
        output = functional_call(
            module, get_parameter_and_buffer_dicts(), args=args, kwargs=kwargs
        )
        on_forward_end()
        module.forward = forward
        return output

    module.forward = forward


class _ModuleOffloader(ABC):
    def __init__(
        self,
        mode: str,
        module: torch.nn.Module,
        alt_stream: torch.cuda.Stream,
        whitelist_param_names: List[str],
        resident_parameter_ids: set[int],
    ):
        self.mode = mode
        self.module = module
        self.device = next(module.parameters()).device
        self.alt_stream = alt_stream

        assert self.device != torch.device("cpu"), (
            "not handled device=cpu case yet (should skip this tensor)"
        )

        self._device_tensors = None
        self._load_event = None

        param_dict = dict(self.module.named_parameters())
        assert all(name in param_dict for name in whitelist_param_names), (
            f"{whitelist_param_names=} {list(param_dict.keys())=}"
        )

        self._param_offloaders = {
            name: _BaseParamOffloader.create(mode, module=module, param_name=name)
            for name in whitelist_param_names
            if id(param_dict[name]) not in resident_parameter_ids
        }

    def post_init(self):
        for name, param_offloader in self._param_offloaders.items():
            param_offloader.post_init()

    def start_onload(self):
        if torch.cuda.is_current_stream_capturing():
            self._device_tensors = self._create_device_tensors()
            self._load_event = None
            return
        self.alt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.alt_stream):
            self._device_tensors = self._create_device_tensors()
            self._load_event = torch.cuda.Event()
            self._load_event.record()

    def offload(self):
        self._device_tensors = None
        self._load_event = None

    def wait_and_get_device_tensors(self):
        assert self._device_tensors is not None
        if torch.cuda.is_current_stream_capturing():
            if self._load_event is not None:
                self._device_tensors = self._create_device_tensors()
                self._load_event = None
            return self._device_tensors
        if self._load_event is not None:
            self._load_event.wait()
        return self._device_tensors

    def _create_device_tensors(self):
        return {k: v.create_device_tensor() for k, v in self._param_offloaders.items()}


class _BaseParamOffloader(ABC):
    @staticmethod
    def create(mode: str, **kwargs) -> "_BaseParamOffloader":
        return {
            "meta": _MetaParamOffloader,
            "cpu": _CpuParamOffloader,
            "shm_cpu": _ShmCpuParamOffloader,
            "sharded_gpu": _ShardedGpuParamOffloader,
        }[mode](**kwargs)

    def __init__(self, module, param_name):
        self._module = module
        self._param_name = param_name

    @property
    def _param(self):
        return getattr(self._module, self._param_name)

    def post_init(self):
        pass

    def create_device_tensor(self):
        raise NotImplementedError


class _MetaParamOffloader(_BaseParamOffloader):
    """Usually used for debugging."""

    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        _move_param_to_meta(module, param_name)

    def create_device_tensor(self):
        return torch.empty_like(self._param.data, device="cuda")


class _CpuParamOffloader(_BaseParamOffloader):
    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        _move_param_to_cpu(self._param, pin_memory=True)

    def create_device_tensor(self):
        output = self._param.to("cuda", non_blocking=True)
        # `.to()` returns a fresh tensor without the parameter's Python attributes,
        # but MoE kernels (e.g. aiter fused_moe) select the preshuffled weight layout
        # via `is_shuffled` on the weight, so carry it over to the device copy.
        if getattr(self._param, "is_shuffled", False):
            output.is_shuffled = True
        return output


class _ShmCpuParamOffloader(_BaseParamOffloader):
    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        self._rank = get_naive_distributed().get_rank()
        self._world_size = get_naive_distributed().get_world_size()

        assert get_parallel().tp_size == 1, "not yet support tp_size!=1"
        assert self._param.data.is_contiguous(), (
            f"not yet support non-contiguous tensor {self._param.shape=} {self._param.stride()=}"
        )

        self.shm_cpu_data = get_host_shared_memory_manager().malloc(
            shape=self._param.shape, dtype=self._param.dtype
        )

        if self._rank == 0:
            self.shm_cpu_data.copy_(self._param.data.to("cpu"))
            self._param.data = self.shm_cpu_data
        else:
            _move_param_to_meta(self._module, self._param_name)
        get_naive_distributed().barrier()

    def post_init(self):
        if self._rank == 0:
            assert self.shm_cpu_data.data_ptr() == self._param.data.data_ptr(), (
                f"{self.shm_cpu_data.data_ptr()=} {self._param.data.data_ptr()=} {self.shm_cpu_data=} {self._param.data=}"
            )

        _move_param_to_meta(self._module, self._param_name)

    def create_device_tensor(self):
        return self.shm_cpu_data.to("cuda", non_blocking=True)


def update_param(param, new_tensor):
    """Update parameter while keeping properties needed by Offloader (e.g. pinned host memory)."""

    if param.device == new_tensor.device:
        param.data = new_tensor
    else:
        assert param.device == torch.device("cpu"), (
            f"{param.device=} {new_tensor.device=}"
        )
        param.data = _create_cpu_data(new_tensor, pin_memory=True)


def _move_param_to_cpu(param, pin_memory: bool):
    param.data = _create_cpu_data(param.data, pin_memory=pin_memory)


def _create_cpu_data(data, pin_memory: bool):
    cpu_data = _empty_strided_like(
        data,
        device="cpu",
        pin_memory=pin_memory,
    )
    cpu_data.copy_(data)
    return cpu_data


def _move_param_to_meta(module, param_name):
    old_param = getattr(module, param_name)
    old_param_type = type(old_param)

    new_data = old_param.data.to("meta")

    if old_param_type == ModelWeightParameter:
        # manually checked how `w13_weight` and `w2_weight` are constructed
        new_param = ModelWeightParameter(
            data=new_data,
            **{
                k: getattr(old_param, k)
                for k in ["input_dim", "output_dim", "weight_loader"]
            },
        )
    elif old_param_type == torch.nn.Parameter:
        new_param = torch.nn.Parameter(
            data=new_data,
            requires_grad=False,
        )
        if hasattr(old_param, "weight_loader"):
            new_param.weight_loader = old_param.weight_loader
        else:
            new_param.weight_loader = lambda *args, **kwargs: None
    else:
        raise ValueError(f"Unknown {old_param_type=} {old_param=}")

    setattr(module, param_name, new_param)


def _empty_strided_like(x: torch.Tensor, device, pin_memory=False):
    return torch.empty_strided(
        size=x.size(),
        stride=x.stride(),
        dtype=x.dtype,
        layout=x.layout,
        device=device,
        pin_memory=pin_memory,
    )


# ----------------------------------------- ShardedGpu ------------------------------------------------------


# TODO unify with ShmCpu mode
class _ShardedGpuParamOffloader(_BaseParamOffloader):
    def __init__(self, module, param_name):
        super().__init__(module, param_name)
        self._rank = get_naive_distributed().get_rank()
        self._world_size = get_naive_distributed().get_world_size()

        assert get_parallel().tp_size == 1, "not yet support tp_size!=1"
        assert self._param.data.is_contiguous(), (
            f"not yet support non-contiguous tensor {self._param.shape=} {self._param.stride()=}"
        )

        if self._rank == 0:
            _move_param_to_cpu(self._param, pin_memory=True)
        else:
            _move_param_to_meta(self._module, self._param_name)

        self.sharded_param_handles = None

    def post_init(self):
        # check again since it may be changed
        assert self._param.data.is_contiguous(), (
            f"not yet support non-contiguous tensor {self._param.shape=} {self._param.stride()=}"
        )

        scatter_src = self._param.data

        logger.info(
            f"[offloader] post_init {scatter_src.nbytes=} {scatter_src.dtype=} {scatter_src.shape=} {torch.cuda.memory_allocated()=}"
        )

        if self._rank == 0:
            scatter_src = scatter_src.to("cuda")
        scatter_list = _even_chunk(scatter_src, self._world_size)

        sharded_param = torch.empty(
            scatter_list[0].shape, dtype=scatter_list[0].dtype, device="cuda"
        )
        self.sharded_param_handles = _create_shared_buffer_tensors(
            local_tensor=sharded_param
        )

        get_naive_distributed().scatter(
            sharded_param, scatter_list if self._rank == 0 else None
        )

        _move_param_to_meta(self._module, self._param_name)

    def create_device_tensor(self):
        output = _empty_strided_like(self._param, device="cuda")
        output_chunks = output.chunk(self._world_size)

        for index in range(self._world_size):
            src_rank = (self._rank + index) % self._world_size
            src_buf = self.sharded_param_handles[src_rank]
            output_chunks[src_rank].copy_(src_buf)

        return output


def _even_chunk(x: torch.Tensor, chunks: int):
    assert x.shape[0] % chunks == 0, f"{x.shape=} {chunks=}"
    return list(x.chunk(chunks))


def _create_shared_buffer_tensors(local_tensor: torch.Tensor) -> List[torch.Tensor]:
    self_rank = get_naive_distributed().get_rank()
    world_size = get_naive_distributed().get_world_size()

    object_list = get_naive_distributed().all_gather_object(
        dict(
            dup_serialized_local_tensor=[
                (
                    None
                    if interesting_rank == self_rank
                    else MultiprocessingSerializer.serialize(local_tensor)
                )
                for interesting_rank in range(world_size)
            ]
        )
    )

    output_tensors = []
    for output_rank in range(world_size):
        remote_serialized_tensor = object_list[output_rank][
            "dup_serialized_local_tensor"
        ][self_rank]
        if output_rank == self_rank:
            assert remote_serialized_tensor is None
            output_tensors.append(local_tensor)
        else:
            output_tensors.append(
                MultiprocessingSerializer.deserialize(remote_serialized_tensor)
            )

    return output_tensors
