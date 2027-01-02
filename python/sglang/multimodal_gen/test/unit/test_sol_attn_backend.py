import unittest
from unittest.mock import MagicMock, patch

from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (
    SolAttn2Metadata,
    SolAttnImpl,
    _get_sol_attn_runtime_config,
    _parse_layer_ranges,
    parse_sol_block_tile,
    resolve_rocm_sol_recipe,
)


class TestSolAttnBackend(unittest.TestCase):
    def test_parse_layer_ranges(self):
        self.assertEqual(_parse_layer_ranges("0,1,3-5"), frozenset({0, 1, 3, 4, 5}))

    def test_dense_backend_aliases(self):
        for raw, expected in (
            ("fa", "fa"),
            ("sage", "sage_attn"),
            ("sage_attn", "sage_attn"),
        ):
            server_args = MagicMock()
            server_args.attention_backend_config = {"dense_backend": raw}
            with patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
                return_value=server_args,
            ):
                self.assertEqual(
                    _get_sol_attn_runtime_config()["dense_backend"], expected
                )
        server_args = MagicMock()
        server_args.attention_backend_config = {"dense_backend": "torch_sdpa"}
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
                return_value=server_args,
            ),
            self.assertRaises(ValueError),
        ):
            _get_sol_attn_runtime_config()

    def test_dense_guard_uses_early_steps(self):
        impl = SolAttnImpl(
            num_heads=8,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            prefix="blocks.5.attn",
        )
        ctx = MagicMock()
        ctx.current_timestep = 3
        server_args = MagicMock()
        server_args.attention_backend_config = {
            "dense_steps": 10,
            "dense_layers": "0,1",
        }
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
                return_value=server_args,
            ),
            patch(
                "sglang.multimodal_gen.runtime.managers.forward_context.get_forward_context",
                return_value=ctx,
            ),
        ):
            self.assertTrue(impl._should_use_dense())

    def test_sparse_layer_after_dense_guard(self):
        impl = SolAttnImpl(
            num_heads=8,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            prefix="blocks.5.attn",
        )
        ctx = MagicMock()
        ctx.current_timestep = 20
        server_args = MagicMock()
        server_args.attention_backend_config = {
            "dense_steps": 10,
            "dense_layers": "0,1",
        }
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
                return_value=server_args,
            ),
            patch(
                "sglang.multimodal_gen.runtime.managers.forward_context.get_forward_context",
                return_value=ctx,
            ),
        ):
            self.assertFalse(impl._should_use_dense())

    def test_parse_sol_block_tile_and_rocm_recipe(self):
        self.assertIsNone(parse_sol_block_tile(None))
        self.assertIsNone(parse_sol_block_tile("auto"))
        self.assertEqual(parse_sol_block_tile("64x64"), (64, 64))
        self.assertEqual(parse_sol_block_tile("256,128"), (256, 128))
        self.assertEqual(parse_sol_block_tile([64, 64]), (64, 64))
        for bad_tile in ("64", "0x64", "-64x64", (64,)):
            with self.assertRaises(ValueError):
                parse_sol_block_tile(bad_tile)

        self.assertEqual(resolve_rocm_sol_recipe("auto", version=2), "f6f4")
        self.assertEqual(resolve_rocm_sol_recipe(None, version=1), "mxfp8")
        self.assertEqual(resolve_rocm_sol_recipe("MXFP4", version=2), "mxfp4")
        with self.assertRaises(ValueError):
            resolve_rocm_sol_recipe("nvfp4", version=2)

    def test_runtime_config_parses_v2_knobs_and_rejects_bad_version(self):
        server_args = MagicMock()
        server_args.attention_backend_config = {
            "version": 2,
            "beta": 0.8,
            "recipe": "f6f4",
            "block_tile": "64x64",
        }
        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
            return_value=server_args,
        ):
            cfg = _get_sol_attn_runtime_config()
        self.assertEqual(cfg["version"], 2)
        self.assertAlmostEqual(cfg["beta"], 0.8)
        self.assertEqual(cfg["recipe"], "f6f4")
        self.assertEqual(cfg["block_tile"], (64, 64))

        server_args.attention_backend_config = {"version": 3}
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
                return_value=server_args,
            ),
            self.assertRaises(ValueError),
        ):
            _get_sol_attn_runtime_config()

    def test_sol_attn_preserves_packed_trailing_padding_and_rocm_guards(self):
        import torch

        q = torch.zeros((10, 4, 128), dtype=torch.bfloat16)
        cu = torch.tensor([0, 8, 10], dtype=torch.int32)
        meta = SolAttn2Metadata(prefix_tokens=2, used=8, total=10, beta=1.35)
        dense_sentinel = torch.ones_like(q)
        sparse_sentinel = torch.full_like(q, 2.0)
        ctx = MagicMock()
        ctx.attn_metadata = meta
        ctx.current_timestep = 20
        server_args = MagicMock()
        server_args.attention_backend_config = {
            "version": 2,
            "dense_steps": 3,
            "dense_layers": "",
        }

        refiner = SolAttnImpl(
            num_heads=4,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            prefix="token_refiner.blocks.0.attn",
            packed_trailing_padding=True,
        )
        dit_block = SolAttnImpl(
            num_heads=4,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            prefix="blocks.5.attn",
            packed_trailing_padding=True,
        )
        self.assertTrue(refiner.packed_trailing_padding)
        self.assertTrue(dit_block.packed_trailing_padding)

        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.current_platform.is_rocm",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.platforms.aiter.USE_AITER_GFX95",
                True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_forward_context_or_none",
                return_value=ctx,
            ),
            patch(
                "sglang.multimodal_gen.runtime.managers.forward_context.get_forward_context",
                return_value=ctx,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.get_global_server_args",
                return_value=server_args,
            ),
            patch.object(refiner, "_dense_rocm_varlen", return_value=dense_sentinel),
            patch.object(
                refiner,
                "_run_sol_attn2_rocm",
                side_effect=AssertionError("token_refiner must stay dense"),
            ),
            patch.object(dit_block, "_dense_rocm_varlen", return_value=dense_sentinel),
            patch.object(
                dit_block, "_run_sol_attn2_rocm", return_value=sparse_sentinel
            ),
        ):
            out_refiner = refiner.forward_varlen(
                q, q, q, cu_seqlens=cu, max_seqlen=8, cu_seqlens_host=(0, 8, 10)
            )
            out_dit = dit_block.forward_varlen(
                q, q, q, cu_seqlens=cu, max_seqlen=8, cu_seqlens_host=(0, 8, 10)
            )
            # Mismatched cu_seqlens_host must keep even eligible DiT blocks dense.
            out_mismatch = dit_block.forward_varlen(
                q, q, q, cu_seqlens=cu, max_seqlen=8, cu_seqlens_host=(0, 6, 10)
            )
        self.assertIs(out_refiner, dense_sentinel)
        self.assertIs(out_dit, sparse_sentinel)
        self.assertIs(out_mismatch, dense_sentinel)


if __name__ == "__main__":
    unittest.main()
