"""CPU fixtures for the FP8 sparse KV manager and its decode adapter."""

import sys
from contextlib import contextmanager
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    BudgetPlan,
)

PACKED_ROW_BYTES = 656

_MISSING = object()


@contextmanager
def patch_sys_modules(modules):
    """Install fake modules in ``sys.modules`` and restore only those keys.

    ``mock.patch.dict(sys.modules, ...)`` clears and refills the whole dict on
    exit, dropping every module imported inside the block. Re-importing those
    modules can re-run one-time native registrations (e.g. torch's
    ``_inductor_test`` TORCH_LIBRARY) and fail with duplicate registration.
    """
    previous = {name: sys.modules.get(name, _MISSING) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _unavailable_unidex_copy_inplace(*args, **kwargs):
    raise RuntimeError(
        "sgl_kernel_npu is unavailable outside the fp8_kv_manager fixture"
    )


@contextmanager
def fp8_kv_manager(*, page_size=4, resident_rows=4, query_heads=1):
    """Construct the production buffers on CPU with local host storage and mock kernels."""
    budget = BudgetPlan(
        request_rows=4,
        resident_rows=resident_rows,
        context_len=4 * page_size,
        num_layers=2,
        top_k=3,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
        copy_sfa_query_heads=query_heads,
        max_query_width=4,
        cache_tokens=2 * page_size,
        page_size=page_size,
        kv_head_num=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        uses_fp8_kv=True,
    )
    index_pool = SimpleNamespace(
        start_layer=0,
        page_size=page_size,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        store_dtype=torch.int8,
        layer_num=budget.num_layers,
        sparse_kv_budget_plan=budget,
        kv_cache_dim=PACKED_ROW_BYTES,
        get_index_k_buffer=Mock(
            return_value=torch.empty(
                (6, page_size, 1, budget.index_head_dim), dtype=budget.kv_dtype
            )
        ),
    )
    budget.bind_index_k_pool(index_pool)
    request_pool = Mock(
        req_to_token=torch.zeros(
            (budget.request_rows, budget.context_len), dtype=torch.int32
        ),
        device=torch.device("cpu"),
        size=2,
    )
    layers = [
        torch.zeros((budget.host_token_capacity, PACKED_ROW_BYTES), dtype=torch.int8)
        for _ in range(budget.num_layers)
    ]
    host_pool = SimpleNamespace(
        buffers=(layers,), rank=1, publish=Mock(), device_address=torch.Tensor.data_ptr
    )
    kernels = {
        "sgl_kernel_npu.sparsity_driven_kv_offload": SimpleNamespace(
            unidex_copy_inplace=Mock()
        ),
        "sgl_kernel_npu.operators.indexer.fused_prepare_lim_metadata": SimpleNamespace(
            fused_prepare_lim_metadata=Mock()
        ),
    }
    real_unidex_copy_inplace = getattr(
        sys.modules.get("sgl_kernel_npu.sparsity_driven_kv_offload"),
        "unidex_copy_inplace",
        None,
    )
    with patch_sys_modules(kernels):
        package = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload"
        fp8_name = f"{package}.fp8_kv_manager"
        fused_manager_name = f"{package}.fused_manager"
        fp8_was_loaded = fp8_name in sys.modules
        fused_manager_was_loaded = fused_manager_name in sys.modules
        fp8 = import_module(fp8_name)
        fused_manager = import_module(fused_manager_name)
        # Both modules bind unidex_copy_inplace at import time. For modules first
        # imported here, park the attribute on the real kernel (or a raising
        # placeholder) so the cached module never keeps a mock after exit; modules
        # that were already cached keep their binding for patch.object to restore.
        fallback = real_unidex_copy_inplace or _unavailable_unidex_copy_inplace
        if not fp8_was_loaded:
            fp8.unidex_copy_inplace = fallback
        if not fused_manager_was_loaded:
            fused_manager.unidex_copy_inplace = fallback
        unidex_copy_inplace = kernels[
            "sgl_kernel_npu.sparsity_driven_kv_offload"
        ].unidex_copy_inplace
        with (
            patch.object(
                fused_manager,
                "get_eager_max_batch_size",
                return_value=request_pool.size,
            ),
            patch.object(fp8, "get_parallel"),
            patch.object(fp8, "HostKVPool", return_value=host_pool),
            patch.object(fp8.FP8DecodeAdapter, "_load_operator", return_value=Mock()),
            patch.object(
                fp8.FP8SparseKVCacheManager,
                "_load_copy_sfa_operator",
                return_value=Mock(),
            ),
        ):
            manager = fp8.FP8SparseKVCacheManager(
                request_pool, budget.top_k, index_k_pool=index_pool
            )
        with (
            patch.object(fp8, "unidex_copy_inplace", unidex_copy_inplace),
            patch.object(fused_manager, "unidex_copy_inplace", unidex_copy_inplace),
        ):
            yield manager
