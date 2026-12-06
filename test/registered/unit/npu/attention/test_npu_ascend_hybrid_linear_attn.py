"""Unit tests for the Ascend hybrid linear attention backend base."""

import unittest
from typing import Any

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (  # noqa: E402
    AscendMambaAttnBackendBase,
)

_MAX_BS = 2
_DRAFT_TOKEN_NUM = 2
_PAD_SLOT = 99


def _mode(*, decode=False, verify=False) -> Any:
    return type(
        "_Mode",
        (),
        {
            "is_decode_or_idle": lambda self: decode,
            "is_target_verify": lambda self: verify,
            "__repr__": lambda self: f"mode(decode={decode}, verify={verify})",
        },
    )()


def _backend(mamba_indices):
    """Hand-built backend with the buffers ``init_cuda_graph_state`` allocates."""
    backend = object.__new__(AscendMambaAttnBackendBase)
    backend.pad_slot_id = _PAD_SLOT
    backend.device = torch.device("cpu")
    backend.state_indices_list = []
    backend.state_indices_list_gdn = []
    backend.query_start_loc_list = []
    backend.retrieve_next_token_list = []
    backend.retrieve_next_sibling_list = []
    backend.retrieve_parent_token_list = []
    for i in range(_MAX_BS):
        backend.state_indices_list.append(
            torch.full((i + 1,), _PAD_SLOT, dtype=torch.int32, device=backend.device)
        )
        backend.state_indices_list_gdn.append(
            torch.full(
                ((i + 1) * _DRAFT_TOKEN_NUM,),
                _PAD_SLOT,
                dtype=torch.int32,
                device=backend.device,
            )
        )
        backend.query_start_loc_list.append(
            torch.zeros((i + 2,), dtype=torch.int32, device=backend.device)
        )
        for name in (
            "retrieve_next_token_list",
            "retrieve_next_sibling_list",
            "retrieve_parent_token_list",
        ):
            getattr(backend, name).append(
                torch.zeros(
                    (i + 1, _DRAFT_TOKEN_NUM),
                    dtype=torch.int32,
                    device=backend.device,
                )
            )
    backend.cached_cuda_graph_decode_query_start_loc = torch.arange(
        0, _MAX_BS + 1, dtype=torch.int32, device=backend.device
    )
    backend.cached_cuda_graph_verify_query_start_loc = torch.arange(
        0,
        _MAX_BS * _DRAFT_TOKEN_NUM + 1,
        step=_DRAFT_TOKEN_NUM,
        dtype=torch.int32,
        device=backend.device,
    )
    backend.req_to_token_pool = type(
        "_ReqToToken", (), {"get_mamba_indices": lambda self, idx: mamba_indices}
    )()
    return backend


class TestCaptureMetadata(CustomTestCase):
    def _mamba_indices(self, bs):
        return torch.arange(10, 10 + bs, dtype=torch.int32)

    def test_decode_fills_query_start_loc(self):
        backend = _backend(self._mamba_indices(2))

        metadata = backend._capture_metadata(
            bs=2,
            req_pool_indices=torch.tensor([3, 4]),
            forward_mode=_mode(decode=True),
            spec_info=None,
        )

        self.assertEqual(metadata.query_start_loc.tolist(), [0, 1, 2])
        self.assertEqual(metadata.mamba_cache_indices.tolist(), [10, 11])
        # GDN slots are allocated but not filled for plain decode.
        self.assertIsNotNone(metadata.mamba_cache_indices_gdn)
        self.assertEqual(metadata.mamba_cache_indices_gdn.tolist(), [_PAD_SLOT] * 4)
        self.assertIsNone(metadata.retrieve_next_token)

    def test_target_verify_fills_gdn_slots(self):
        backend = _backend(self._mamba_indices(2))
        spec_info: Any = type(
            "_Spec", (), {"draft_token_num": _DRAFT_TOKEN_NUM, "topk": 1}
        )()

        metadata = backend._capture_metadata(
            bs=2,
            req_pool_indices=torch.tensor([3, 4]),
            forward_mode=_mode(verify=True),
            spec_info=spec_info,
        )

        self.assertEqual(metadata.query_start_loc.tolist(), [0, 2, 4])
        self.assertEqual(metadata.mamba_cache_indices.tolist(), [10, 11])
        self.assertIsNotNone(metadata.mamba_cache_indices_gdn)
        self.assertEqual(metadata.mamba_cache_indices_gdn.tolist(), [0, 1, 2, 3])
        self.assertIsNone(metadata.retrieve_next_token)

    def test_target_verify_topk_tree_returns_retrieve_buffers(self):
        backend = _backend(self._mamba_indices(1))
        spec_info: Any = type(
            "_Spec", (), {"draft_token_num": _DRAFT_TOKEN_NUM, "topk": 2}
        )()

        metadata = backend._capture_metadata(
            bs=1,
            req_pool_indices=torch.tensor([3]),
            forward_mode=_mode(verify=True),
            spec_info=spec_info,
        )

        self.assertIsNotNone(metadata.retrieve_next_token)
        self.assertIsNotNone(metadata.retrieve_next_sibling)
        self.assertIsNotNone(metadata.retrieve_parent_token)
        self.assertIsNone(metadata.mamba_cache_indices_gdn)

    def test_invalid_mode_raises(self):
        backend = _backend(self._mamba_indices(1))

        with self.assertRaisesRegex(ValueError, "Invalid forward mode"):
            backend._capture_metadata(
                bs=1,
                req_pool_indices=torch.tensor([3]),
                forward_mode=_mode(),
                spec_info=None,
            )


if __name__ == "__main__":
    unittest.main()
