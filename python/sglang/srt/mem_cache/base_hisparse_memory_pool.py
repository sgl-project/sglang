from typing import Optional

import torch

from sglang.kernels.ops.kvcache.hisparse_slot_mapping import (
    translate_padded_hisparse_locations,
)


class HiSparseDevicePoolMappingMixin:
    def register_mapping(self, full_to_hisparse_device_index_mapping: torch.Tensor):
        self.full_to_hisparse_device_index_mapping = (
            full_to_hisparse_device_index_mapping
        )

    def _translate_loc_to_hisparse_device(
        self,
        compressed_indices: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if compressed_indices.is_cuda and compressed_indices.ndim >= 1:
            return translate_padded_hisparse_locations(
                self.full_to_hisparse_device_index_mapping,
                compressed_indices,
                out_dtype=out_dtype,
            )
        result = self.full_to_hisparse_device_index_mapping[compressed_indices]
        if out_dtype is not None and result.dtype != out_dtype:
            return result.to(out_dtype)
        return result

    def translate_loc_to_hisparse_device(
        self,
        compressed_indices: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return self._translate_loc_to_hisparse_device(
            compressed_indices, out_dtype=out_dtype
        )

    def translate_loc_from_full_to_hisparse_device(
        self,
        full_indices: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return self._translate_loc_to_hisparse_device(
            self.translate_loc_from_full_to_compressed(full_indices),
            out_dtype=out_dtype,
        )
