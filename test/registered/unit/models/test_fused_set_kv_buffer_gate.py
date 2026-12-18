"""Fused RoPE + KV store: ROCm steps aside for a unified window pool, and the
attention layer skips its own store only when RoPE wrote K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import torch

from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import fused_set_kv_buffer
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PublicSubPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_P16 = dict(page_size=16, full_tokens=64 * 16, swa_tokens=64 * 16)


def _unified_pool(**geometry):
    setup_allocator_context()
    return build_unified_bundle(UnifiedGeometry(**geometry, **_P16)).token_to_kv_pool


# Full-side slots 0..7 hold window rows at other window-side slots.
_FULL_TO_SWA = torch.tensor([0, 5, 7, 2, 6, 1, 3, 4], dtype=torch.int32)
_PAGE, _HEADS, _DIM = 2, 1, 4


def _static_window_pool():
    window = PublicSubPool(name=IdSpaceKind.SLIDING_WINDOW, layer_ids=(1,))
    views = {
        IdSpaceKind.SLIDING_WINDOW: SimpleNamespace(requires_physical_write_loc=False)
    }
    buffer = torch.zeros(_FULL_TO_SWA.numel(), _HEADS, _DIM)
    layer_kv = SimpleNamespace(key=lambda: buffer, value=lambda: buffer)
    router = SimpleNamespace(
        sub_pool=lambda name: window if name == window.name else None,
        view=lambda name: views[name],
        read=lambda layer_id: layer_kv,
    )
    return SimpleNamespace(
        layer_router=router,
        page_size=_PAGE,
        full_to_swa_index_mapping=_FULL_TO_SWA,
        get_key_buffer=lambda layer_id: buffer,
        get_value_buffer=lambda layer_id: buffer,
    )


def _layer(layer_id, sliding_window_size):
    return SimpleNamespace(
        layer_id=layer_id,
        sliding_window_size=sliding_window_size,
        tp_k_head_num=_HEADS,
        tp_v_head_num=_HEADS,
        qk_head_dim=_DIM,
        v_head_dim=_DIM,
        k_scale=None,
        v_scale=None,
    )


def _hip_write_slots(pool, layer, out_cache_loc):
    with (
        patch.object(fused_set_kv_buffer, "_is_hip", True),
        patch.object(fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool),
        patch.object(
            fused_set_kv_buffer, "get_kv_layers", return_value=pool.layer_router
        ),
    ):
        arg = fused_set_kv_buffer.create_fused_set_kv_buffer_arg(
            torch.zeros(out_cache_loc.numel(), _HEADS * _DIM),
            layer,
            SimpleNamespace(out_cache_loc=out_cache_loc),
        )
    slots = arg["slot_mapping"]
    if arg["swa_slot_mapping"] is not None:
        slots = arg["swa_slot_mapping"][slots]
    return slots


def _hip_gate(pool, dcp_kv_mask=None) -> bool:
    with (
        patch.object(fused_set_kv_buffer, "_is_hip", True),
        patch.object(fused_set_kv_buffer, "_is_cuda", False),
        patch.object(
            fused_set_kv_buffer,
            "get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ),
        patch.object(fused_set_kv_buffer, "get_token_to_kv_pool", return_value=pool),
    ):
        return fused_set_kv_buffer.enable_fused_set_kv_buffer(
            SimpleNamespace(dcp_kv_mask=dcp_kv_mask)
        )


class TestCudaFusedStoreGate(CustomTestCase):
    def test_bf16_kvarn_owns_its_store_even_in_a_hybrid_pool(self):
        from sglang.srt.mem_cache.kvarn_pool import KVarNPool

        router = SimpleNamespace(sub_pool=lambda name: None)
        dense = SimpleNamespace(dtype=torch.bfloat16, layer_router=router)
        packed = SimpleNamespace(
            dtype=torch.bfloat16,
            layer_router=router,
            supports_fused_kv_store=KVarNPool.supports_fused_kv_store,
        )
        hybrid = SimpleNamespace(
            dtype=torch.bfloat16, layer_router=router, full_kv_pool=packed
        )
        with (
            patch.object(fused_set_kv_buffer, "_is_cuda", True),
            patch.object(fused_set_kv_buffer, "_is_hip", False),
            patch.object(
                fused_set_kv_buffer,
                "get_parallel",
                return_value=SimpleNamespace(dcp_enabled=False),
            ),
            patch.object(fused_set_kv_buffer, "is_cp_active", return_value=False),
            patch.object(fused_set_kv_buffer, "get_token_to_kv_pool") as pool,
        ):
            for label, value, expected in (
                ("dense", dense, True),
                ("kvarn", packed, False),
                ("hybrid", hybrid, False),
            ):
                with self.subTest(pool=label):
                    pool.return_value = value
                    self.assertEqual(
                        fused_set_kv_buffer.enable_fused_set_kv_buffer(
                            SimpleNamespace()
                        ),
                        expected,
                    )


class TestHipFusedStoreGate(CustomTestCase):
    def test_each_layer_of_a_static_window_pool_writes_at_its_own_ids(self):
        pool = _static_window_pool()
        loc = torch.tensor([1, 2, 6])
        full = _hip_write_slots(pool, _layer(0, sliding_window_size=-1), loc)
        window = _hip_write_slots(pool, _layer(1, sliding_window_size=4), loc)
        torch.testing.assert_close(full, loc)
        torch.testing.assert_close(window, _FULL_TO_SWA[loc].long())
        self.assertFalse(torch.equal(full, window))

    def test_a_unified_window_pool_writes_neither_layer_fused(self):
        """Regression: a unified window pool has no full -> window mapping, so the
        fused store wrote window layers at the full side's ids."""
        pool = _unified_pool(chain="swa", full_layer_ids=(0, 1), swa_layer_ids=(2, 3))
        router = pool.layer_router
        self.assertTrue(
            router.view(
                router.sub_pool(IdSpaceKind.SLIDING_WINDOW).name
            ).requires_physical_write_loc
        )
        self.assertFalse(_hip_gate(pool))


class TestRadixAttentionRopeStore(CustomTestCase):
    def _forward(self, positions, can_fuse, enabled):
        rope = MagicMock(
            side_effect=lambda pos, q, k, fused_set_kv_buffer_arg=None: (q, k)
        )
        rope.can_fuse_kv_store.return_value = can_fuse
        layer = radix_attention.RadixAttention(1, _DIM, 1.0, 1, 0, rotary_emb=rope)
        backend = MagicMock()
        q = k = v = torch.zeros(2, _DIM)
        with (
            patch.object(radix_attention, "get_attn_backend", return_value=backend),
            patch.object(
                radix_attention, "padded_extend_real_tokens", return_value=None
            ),
            patch.object(
                fused_set_kv_buffer, "enable_fused_set_kv_buffer", return_value=enabled
            ),
            patch.object(
                fused_set_kv_buffer,
                "create_fused_set_kv_buffer_arg",
                return_value=sentinel.fused_arg,
            ),
        ):
            layer(q, k, v, SimpleNamespace(), positions=positions)
        save_kv_cache = backend.forward.call_args.args[5]
        rope_arg = (
            rope.call_args.kwargs.get("fused_set_kv_buffer_arg")
            if rope.called
            else None
        )
        return rope.called, rope_arg, save_kv_cache

    def test_backend_skips_its_store_only_when_rope_writes_kv(self):
        positions = torch.arange(2)
        cases = [
            ((positions, True, True), (True, sentinel.fused_arg, False)),
            ((positions, False, True), (True, None, True)),
            ((positions, True, False), (True, None, True)),
            ((None, True, True), (False, None, True)),
        ]
        for args, expected in cases:
            with self.subTest(
                can_fuse=args[1], enabled=args[2], rope=args[0] is not None
            ):
                self.assertEqual(self._forward(*args), expected)


if __name__ == "__main__":
    unittest.main()
