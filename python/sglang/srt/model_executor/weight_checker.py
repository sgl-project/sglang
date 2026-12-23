import hashlib
import logging
import time
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict

from sglang.srt.managers.mm_utils import tensor_hash
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import alloc_mmap
from sglang.srt.model_executor.weight_checker_comparator import (
    CHUNK_NUMEL,
    ComparableWeight,
    RawComparable,
    compare_weights,
    select_comparable_weight,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

logger = logging.getLogger(__name__)


class _StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ParallelismInfo(_StrictBaseModel):
    # "target", or a draft role such as "draft" / "draft_step_0"
    role: str
    tp_rank: int
    tp_size: int
    dp_rank: int
    dp_size: int
    pp_rank: int
    pp_size: int
    rank: int
    size: int


class ChecksumInfo(_StrictBaseModel):
    checksums: Dict[str, str]
    per_gpu_checksum: str
    parallelism_info: ParallelismInfo


class CheckEntry(NamedTuple):
    name: str
    should_compare: bool
    comparable: ComparableWeight


class QuantizedWeight(NamedTuple):
    comparable_cls: type[ComparableWeight]
    scale_name: str
    is_shuffled: bool = False


_NON_PERSISTENT_BUFFER_PATTERNS = (
    "cos_sin_cache",
    "cos_cache",
    "sin_cache",
    "inv_freq",
    "freqs_cis",
    "expert_mask_gpu",
    # MRotaryEmbedding's int64 rotary-lane -> position-axis map
    "axis_map",
)


def _is_non_persistent_buffer_name(name: str) -> bool:
    return any(pat in name for pat in _NON_PERSISTENT_BUFFER_PATTERNS)


def _is_skip_weight_check(name, param, skip_tensor_list=None) -> bool:
    # one skip set shared by reset / compare / checksum
    return (
        _is_non_persistent_buffer_name(name)
        or getattr(param, "_skip_weight_check", False)
        or any(pat in name for pat in (skip_tensor_list or ()))
    )


def overall_checksum(checksums: Dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(checksums):
        h.update(name.encode())
        h.update(checksums[name].encode())
    return h.hexdigest()


def _padded(nbytes: int, align: int) -> int:
    return (nbytes + align - 1) // align * align


class _ArenaAllocator:
    """Bump-allocates aligned views out of one mmap arena, so the whole snapshot is one munmap."""

    def __init__(self, total_bytes: int, align: int):
        self.arena = alloc_mmap((max(total_bytes, align),), torch.uint8)
        self._align = align
        self._pointer = 0

    def allocate(self, like: torch.Tensor) -> torch.Tensor:
        start = self._pointer
        self._pointer += _padded(like.nbytes, self._align)
        assert self._pointer <= len(self.arena)
        return self.arena[start : start + like.nbytes].view(like.dtype).view(like.shape)


class WeightChecker:
    def __init__(self, *, get_model: Callable[[], Any]):
        self._get_model = get_model
        # Capture the runner placement before its draft scope exits.
        parallel = get_parallel()
        self._placement = dict(
            tp_rank=parallel.tp_rank,
            tp_size=parallel.tp_size,
            dp_rank=parallel.dp_rank if parallel.dp_rank is not None else 0,
            dp_size=parallel.attn_dp_size,
            pp_rank=parallel.pp_rank,
            pp_size=parallel.pp_size,
        )
        self._snapshot_tensors = None
        self._snapshot_arena = None

    def handle(
        self,
        action: str,
        allow_quant_error: bool = False,
        skip_tensor_list: Optional[List[str]] = None,
        names: Optional[List[str]] = None,
        *,
        role: str,
    ) -> Optional[Dict]:
        logger.info(
            f"[WeightChecker] handle action={action} "
            f"allow_quant_error={allow_quant_error} skip_tensor_list={skip_tensor_list} names={names}"
        )
        if action == "snapshot":
            return self._snapshot()
        elif action == "reset_tensors":
            return self._reset_tensors(skip_tensor_list)
        elif action == "compare":
            return self._compare(
                allow_quant_error=allow_quant_error, skip_tensor_list=skip_tensor_list
            )
        elif action == "checksum":
            return self._compute_checksum(skip_tensor_list, role=role)
        elif action == "raw_checksum":
            return self._compute_raw_checksum(names, role=role)
        elif action == "kernel_state_checksum":
            return self._compute_kernel_state_checksum(role=role)
        else:
            raise Exception(f"Unsupported {action=}")

    def _snapshot(self):
        named_params = [(name, param.data) for name, param in self._model_state()]
        align = 64  # torch CPU-allocator alignment
        allocator = _ArenaAllocator(
            sum(_padded(p.nbytes, align) for _, p in named_params), align
        )
        snapshot_tensors = {}
        for name, param in named_params:
            view = allocator.allocate(param)
            view.copy_(param.detach())
            snapshot_tensors[name] = view
        assert len(snapshot_tensors) == len(named_params), (
            "should not have duplicated tensor name"
        )
        # publish only after every copy succeeded, so a failed snapshot holds no arena
        self._snapshot_arena = allocator.arena
        self._snapshot_tensors = snapshot_tensors

    def _skip_compare_names(
        self, skip_tensor_list: Optional[List[str]] = None
    ) -> Set[str]:
        return {
            name
            for name, param in self._model_state()
            if _is_skip_weight_check(name, param, skip_tensor_list)
        }

    def _reset_tensors(self, skip_tensor_list: Optional[List[str]] = None):
        assert_weight_cache_inactive("reset_tensors")
        for name, param in self._model_state():
            # reset must skip exactly what compare skips
            if _is_skip_weight_check(name, param, skip_tensor_list):
                continue
            param.copy_(_random_like(param))

    def _compare(
        self,
        allow_quant_error: bool = False,
        skip_tensor_list: Optional[List[str]] = None,
    ):
        assert self._snapshot_tensors is not None

        quantized_set = _build_quantized_set(self._get_model())
        skip_compare_names = self._skip_compare_names(skip_tensor_list)
        _check_tensors(
            expect_tensors=_build_check_entries(
                self._snapshot_tensors, skip_compare_names, quantized_set
            ),
            actual_tensors=_build_check_entries(
                dict(self._model_state()), skip_compare_names, quantized_set
            ),
            allow_quant_error=allow_quant_error,
        )
        self._snapshot_tensors = None
        self._snapshot_arena = None

    def _compute_checksum(
        self, skip_tensor_list: Optional[List[str]] = None, *, role: str
    ) -> Dict:
        current_platform.synchronize()
        start = time.perf_counter()

        quantized_set = _build_quantized_set(self._get_model())
        skip_compare_names = self._skip_compare_names(skip_tensor_list)

        # Hash the dequantized weight so two (qweight, scale) pairs with the same
        # bf16 hash equal.
        checksums = {}
        for name, should_compare, comparable in _build_check_entries(
            dict(self._model_state()), skip_compare_names, quantized_set
        ):
            if should_compare:
                checksums[name] = _hash_tensor(comparable.dequantize().data)

        overall = overall_checksum(checksums)

        current_platform.synchronize()
        elapsed = time.perf_counter() - start
        logger.info(
            f"[WeightChecker] checksum computed for {len(checksums)} tensors in {elapsed:.3f}s"
        )

        info = ChecksumInfo(
            checksums=checksums,
            per_gpu_checksum=overall,
            parallelism_info=self._parallelism_info(role=role),
        )
        return info.model_dump()

    def _compute_raw_checksum(self, names: Optional[List[str]], *, role: str) -> Dict:
        params = {
            name: tensor
            for name, tensor in self._model_state()
            if not _is_non_persistent_buffer_name(name)
        }
        if names is not None and (missing := sorted(set(names) - params.keys())):
            raise ValueError(
                f"raw_checksum names unavailable on {role} runner "
                f"at {self._placement}: {missing}"
            )
        checksums = {
            name: _sha256_tensor(params[name].data)
            for name in (params if names is None else names)
        }
        info = ChecksumInfo(
            checksums=checksums,
            per_gpu_checksum=overall_checksum(checksums),
            parallelism_info=self._parallelism_info(role=role),
        )
        return info.model_dump()

    def _compute_kernel_state_checksum(self, *, role: str) -> Dict:
        """Raw-byte checksums of everything the forward pass can read.

        ``raw_checksum`` covers the tensors a weight update writes. A model also
        keeps tensors it derives from them as plain attributes (MLA ``w_kc`` /
        ``w_vc``, kernel scale caches); an update that writes the parameters
        without going through the model's own post-processing leaves those
        stale, and only this checksum can tell.
        """
        checksums = {
            name: _sha256_tensor(tensor.data)
            for name, tensor in self._kernel_state()
            if not _is_non_persistent_buffer_name(name)
        }
        info = ChecksumInfo(
            checksums=checksums,
            per_gpu_checksum=overall_checksum(checksums),
            parallelism_info=self._parallelism_info(role=role),
        )
        return info.model_dump()

    def _kernel_state(self) -> Iterator[Tuple[str, torch.Tensor]]:
        """Parameters and buffers, then every other tensor a module holds as an attribute."""
        registered = set()
        for name, tensor in self._model_state():
            registered.add(_view_identity(tensor))
            yield name, tensor
        for module_name, module in self._get_model().named_modules():
            for attr, value in vars(module).items():
                if attr in _MODULE_REGISTRY_ATTRS:
                    continue
                for suffix, tensor in _tensors_in(value):
                    # An attribute may alias a registered tensor. Only the same view is skipped: another view of
                    # the same storage (a transpose) is what a kernel reads, so it is hashed in its own layout.
                    if _view_identity(tensor) in registered:
                        continue
                    registered.add(_view_identity(tensor))
                    yield ".".join(filter(None, (module_name, attr + suffix))), tensor

    def _parallelism_info(self, *, role: str) -> ParallelismInfo:
        # Read the current WORLD rank because elastic scale-up can change it.
        return ParallelismInfo(
            role=role,
            rank=dist.get_rank() if dist.is_initialized() else 0,
            size=dist.get_world_size() if dist.is_initialized() else 1,
            **self._placement,
        )

    def _model_state(self):
        model = self._get_model()
        yield from model.named_parameters()
        ignored_buffers = {
            module.get_buffer(name)
            for module in model.modules()
            for name in getattr(module, "_weight_checker_ignored_buffers", ())
        }
        for name, buffer in model.named_buffers():
            if buffer not in ignored_buffers:
                yield name, buffer


# nn.Module's own containers; _model_state already walks the first two
_MODULE_REGISTRY_ATTRS = ("_parameters", "_buffers", "_modules")


def _tensors_in(value) -> Iterator[Tuple[str, torch.Tensor]]:
    """A tensor attribute, or the tensors directly inside a tuple / list / dict attribute."""
    if isinstance(value, torch.Tensor):
        yield "", value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            if isinstance(item, torch.Tensor):
                yield f".{index}", item
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, torch.Tensor):
                yield f".{key}", item


def _view_identity(t: torch.Tensor) -> tuple:
    return str(t.device), t.data_ptr(), t.dtype, tuple(t.shape), t.stride()


def _hash_tensor(t: torch.Tensor) -> str:
    return f"{tensor_hash(t):016x}"


def _sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().flatten().view(torch.uint8).numpy()
    ).hexdigest()


def _check_tensors(
    expect_tensors: Iterable[CheckEntry],
    actual_tensors: Iterable[CheckEntry],
    allow_quant_error: bool = False,
):
    good_names = []
    error_messages = []
    info_messages = []

    for (expect_name, should_compare, expect_comparable), (
        actual_name,
        actual_should_compare,
        actual_comparable,
    ) in zip(expect_tensors, actual_tensors, strict=True):
        if ".cos_sin_cache" in expect_name:
            # skip cos/sin cache which is deterministic from shape and dtype and may have different shapes due to different implementations.
            continue
        assert expect_name == actual_name, f"{expect_name=} {actual_name=}"
        assert should_compare == actual_should_compare, (
            f"{should_compare=} {actual_should_compare=}"
        )
        name = expect_name

        try:
            equal, max_abs_err, mean_abs_err, num_exceed = compare_weights(
                expect_comparable, actual_comparable
            )
        except Exception as e:
            e.add_note(
                f"when handling {name=} expect={expect_comparable!r} actual={actual_comparable!r}"
            )
            raise
        if equal:
            good_names.append(name)
            continue
        msg = (
            f"name={name} "
            f"max_abs_err={max_abs_err} "
            f"mean_abs_err={mean_abs_err} "
            f"num_exceed={num_exceed} "
            f"expect={expect_comparable!r} actual={actual_comparable!r} "
        )
        if not should_compare:
            info_messages.append(msg)
        elif allow_quant_error and num_exceed == 0:
            info_messages.append(msg + "(within quantization ULP tolerance)")
        else:
            error_messages.append(msg)

    logger.info(f"[check_tensors] equal tensors: {good_names}")
    if len(info_messages) > 0:
        logger.info(f"[check_tensors] info: {info_messages}")
    if len(error_messages) > 0:
        raise Exception("check tensor equality failed:\n" + "\n".join(error_messages))


def _random_like(t: torch.Tensor):
    device = t.device
    shape = t.shape
    dtype = t.dtype

    if dtype.is_floating_point:
        out = torch.empty(shape, device=device, dtype=dtype)
        for chunk in out.view(-1).split(CHUNK_NUMEL):
            chunk.copy_(
                torch.rand(chunk.shape, device=device, dtype=torch.float32).to(dtype)
            )
        return out

    if dtype == torch.bool:
        return torch.rand(shape, device=device) > 0.5

    info = torch.iinfo(dtype)
    return torch.randint(
        low=int(info.min), high=int(info.max), size=shape, device=device, dtype=dtype
    )


def _build_quantized_set(model) -> Dict[str, QuantizedWeight]:
    """Run the router over the model: {weight_name: QuantizedWeight} for each
    quantized weight; weights absent from the set compare raw."""
    quantized_set = {}
    for module_name, module in model.named_modules():
        comparable_cls = select_comparable_weight(getattr(module, "quant_method", None))
        if comparable_cls is None:
            continue
        prefix = f"{module_name}." if module_name else ""
        own = dict(module.named_parameters(recurse=False))
        for name, parameter in own.items():
            scale = name.replace("weight", comparable_cls.SCALE_SUFFIX)
            if name.endswith("weight") and scale in own:
                quantized_set[prefix + name] = QuantizedWeight(
                    comparable_cls,
                    prefix + scale,
                    getattr(parameter, "is_shuffled", False),
                )
    return quantized_set


def _build_check_entries(
    raw: Dict[str, torch.Tensor],
    skip_compare_names: Set[str],
    quantized_set: Optional[Dict[str, QuantizedWeight]] = None,
) -> Iterable[CheckEntry]:
    """Yields a CheckEntry per weight; quantized weights consume their scale, everything
    else is raw."""
    skip_compare_names = set(skip_compare_names)
    quantized_set = quantized_set or {}
    scale_names = {qw.scale_name for qw in quantized_set.values()}

    for name, tensor in raw.items():
        if name in scale_names:
            continue  # compared via its weight's comparable
        if name in quantized_set:
            qw = quantized_set[name]
            yield CheckEntry(
                name,
                True,
                qw.comparable_cls(
                    tensor, raw[qw.scale_name], is_shuffled=qw.is_shuffled
                ),
            )
        else:
            should_compare = name not in skip_compare_names and (
                not _is_non_persistent_buffer_name(name)
            )
            yield CheckEntry(name, should_compare, RawComparable(tensor))
