"""CPU unit tests for the diffusion GGUF load path.

These cover the two things that must hold before any GPU run is meaningful:
the header-derived tensor layout (which is what lets the generic weight loader
work unchanged) and the quant-method selection per layer.
"""

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType as WeightType

from sglang.multimodal_gen.configs.models.dits.qwenimage21 import (
    QwenImage21ArchConfig,
    QwenImage21DitConfig,
)
from sglang.multimodal_gen.configs.models.dits.wanvideo import WanVideoArchConfig
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.gguf import (
    GGUFConfig,
    GGUFLinearMethod,
)
from sglang.multimodal_gen.runtime.loader.gguf_weights import (
    GGUFTensorMeta,
    gguf_weights_iterator,
    names_gguf_checkpoint,
    read_gguf_tensor_meta,
    remap_gguf_tensor_meta,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    _resolve_gguf_quant_load_spec,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.models.dits.qwen_image21 import (
    QwenImage21Attention,
    QwenImage21Transformer2DModel,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
    WanI2VCrossAttention,
    WanTransformer3DModel,
    WanTransformerBlock,
)
from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
    MiniMaxH3Qwen3VLEncoder,
)
from sglang.srt.hf_transformers import check_gguf_file
from sglang.srt.layers.quantization.gguf import UNQUANTIZED_TYPES

_F32 = WeightType.F32
_BF16 = WeightType.BF16
_Q4_K = WeightType.Q4_K

_Q4_K_BLOCK, _Q4_K_TYPE_SIZE = 256, 144


def _kv_string(key: str, value: str, bo: str = "<") -> bytes:
    out = struct.pack(f"{bo}Q", len(key)) + key.encode()
    out += struct.pack(f"{bo}I", 8)  # value type: string
    out += struct.pack(f"{bo}Q", len(value)) + value.encode()
    return out


def _kv_u64_array(key: str, values: list[int], bo: str = "<") -> bytes:
    out = struct.pack(f"{bo}Q", len(key)) + key.encode()
    out += struct.pack(f"{bo}IIQ", 9, 10, len(values))
    out += b"".join(struct.pack(f"{bo}Q", value) for value in values)
    return out


def _write_gguf(
    path: Path,
    tensors: list[tuple[str, list[int], int, bytes]],
    byte_order: str = "<",
    metadata: tuple[bytes, ...] = (),
) -> None:
    """Write a minimal GGUF v3 file containing ``tensors``.

    Each entry is ``(name, ne_dims, ggml_type, payload)`` where ``ne_dims`` is in
    GGUF order (fastest-varying first). ``byte_order`` is a struct prefix; pass
    ``">"`` on a little-endian host to produce a file gguf-py reports as
    swapped.
    """
    bo = byte_order
    header = b"GGUF" + struct.pack(f"{bo}I", 3)
    header += struct.pack(f"{bo}QQ", len(tensors), 1 + len(metadata))
    header += _kv_string("general.architecture", "test", bo)
    header += b"".join(metadata)

    # Tensor info blocks, then padded data.
    infos = b""
    offset = 0
    alignment = 32
    payloads = []
    for name, dims, ggml_type, payload in tensors:
        infos += struct.pack(f"{bo}Q", len(name)) + name.encode()
        infos += struct.pack(f"{bo}I", len(dims))
        infos += b"".join(struct.pack(f"{bo}Q", d) for d in dims)
        infos += struct.pack(f"{bo}I", ggml_type)
        infos += struct.pack(f"{bo}Q", offset)
        payloads.append(payload)
        padded = (len(payload) + alignment - 1) // alignment * alignment
        offset += padded

    body = header + infos
    pad = (alignment - len(body) % alignment) % alignment
    body += b"\0" * pad
    for payload in payloads:
        padded = (len(payload) + alignment - 1) // alignment * alignment
        body += payload + b"\0" * (padded - len(payload))
    path.write_bytes(body)


class TestMiniMaxH3GGUFPatchEmbedding(unittest.TestCase):
    @staticmethod
    def _encoder(dtype=torch.float32):
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        torch.nn.Module.__init__(encoder)
        encoder.selected_lm_layer = 50
        encoder.model = torch.nn.Module()
        encoder.model.visual = torch.nn.Module()
        encoder.model.visual.patch_embed = torch.nn.Module()
        encoder.model.visual.patch_embed.proj = torch.nn.Conv3d(
            3, 4, (2, 2, 2), bias=False, dtype=dtype
        )
        return encoder

    def test_folded_patch_weight_from_gguf_matches_conv3d(self):
        # H3 GGUF stores (out * in, temporal, height, width), without an
        # original-shape field. Distinct channel values catch axis mixups.
        source = torch.arange(96, dtype=torch.float32).reshape(4, 3, 2, 2, 2)
        source = source.sub(48).div(32).to(torch.bfloat16)
        name = "visual.patch_embed.proj.weight"
        target_name = f"model.{name}"
        inputs = torch.arange(3 * 4 * 5 * 6).reshape(1, 3, 4, 5, 6).float() / 100
        expected = torch.nn.functional.conv3d(inputs, source.float())

        for original_shape in (False, True):
            with self.subTest(original_shape=original_shape):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "patch.gguf"
                    metadata = (
                        (
                            _kv_u64_array(
                                f"comfy.gguf.orig_shape.{name}", list(source.shape)
                            ),
                        )
                        if original_shape
                        else ()
                    )
                    _write_gguf(
                        path,
                        [
                            (
                                name,
                                [2, 2, 2, 12],
                                _BF16,
                                source.view(torch.int16).numpy().tobytes(),
                            )
                        ],
                        metadata=metadata,
                    )
                    meta = read_gguf_tensor_meta(str(path))
                    self.assertEqual(
                        meta[name].logical_shape,
                        tuple(source.shape) if original_shape else (12, 2, 2, 2),
                    )
                    encoder = self._encoder()
                    loaded = encoder.load_weights(
                        gguf_weights_iterator(str(path), meta)
                    )

                self.assertEqual(loaded, {target_name})
                projection = encoder.model.visual.patch_embed.proj
                torch.testing.assert_close(
                    projection.weight, source.float(), rtol=0, atol=0
                )
                torch.testing.assert_close(projection(inputs), expected, rtol=0, atol=0)

    def test_folded_patch_weight_keeps_checkpoint_mapping(self):
        encoder = self._encoder(torch.bfloat16)
        encoder._keep_checkpoint_mapping = True
        source = torch.arange(96).to(torch.bfloat16).reshape(12, 2, 2, 2)
        encoder.load_weights([("model.visual.patch_embed.proj.weight", source)])
        weight = encoder.model.visual.patch_embed.proj.weight
        self.assertEqual(weight.data_ptr(), source.data_ptr())
        torch.testing.assert_close(weight, source.reshape(4, 3, 2, 2, 2))

    def test_other_equal_size_shapes_are_rejected(self):
        for shape in ((4, 6, 2, 2), (12, 2, 4), (96,)):
            with self.subTest(shape=shape):
                encoder = self._encoder()
                with self.assertRaisesRegex(RuntimeError, "checkpoint=.*parameter="):
                    encoder.load_weights(
                        [("visual.patch_embed.proj.weight", torch.ones(shape))]
                    )

    def test_other_conv3d_weights_are_not_reshaped(self):
        encoder = self._encoder()
        encoder.model.visual.other = torch.nn.Conv3d(3, 4, (2, 2, 2), bias=False)
        with self.assertRaisesRegex(RuntimeError, "checkpoint=.*parameter="):
            encoder.load_weights([("visual.other.weight", torch.ones(12, 2, 2, 2))])


class TestGGUFTensorMeta(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_quantized_layout_is_packed_rows(self):
        """A quantized weight is registered as (out_features, row_bytes) uint8."""
        out_features, in_features = 4, 512
        row_bytes = in_features // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE
        payload = bytes(out_features * row_bytes)
        path = self.tmp / "q.gguf"
        # GGUF stores ne fastest-varying first: [in, out].
        _write_gguf(path, [("w.weight", [in_features, out_features], _Q4_K, payload)])

        meta = read_gguf_tensor_meta(str(path))["w.weight"]
        self.assertEqual(meta.ggml_type, _Q4_K)
        self.assertTrue(meta.is_quantized)
        # logical_shape is torch order, i.e. reversed from the file.
        self.assertEqual(meta.logical_shape, (out_features, in_features))
        self.assertEqual(meta.stored_shape, (out_features, row_bytes))
        self.assertEqual(meta.stored_dtype, torch.uint8)
        # The layer registers `qweight`, so that is what the iterator must yield.
        self.assertEqual(meta.param_name, "w.qweight")

    def test_comfy_original_shape_restores_matrix_rows(self):
        path = self.tmp / "comfy.gguf"
        logical_shape = [4, 512]
        payload = bytes(4 * 512 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE)
        _write_gguf(
            path,
            [("w.weight", [256, 8], _Q4_K, payload)],
            metadata=(_kv_u64_array("comfy.gguf.orig_shape.w.weight", logical_shape),),
        )

        meta = read_gguf_tensor_meta(str(path))["w.weight"]

        self.assertEqual(meta.logical_shape, (4, 512))
        self.assertEqual(meta.stored_shape, (4, 288))

    def test_comfy_non_aligned_rows_dequantize_during_load(self):
        path = self.tmp / "comfy-unaligned.gguf"
        logical_shape = [2, 384]
        payload = bytes(2 * 384 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE)
        _write_gguf(
            path,
            [("vision.weight", [256, 3], _Q4_K, payload)],
            metadata=(
                _kv_u64_array("comfy.gguf.orig_shape.vision.weight", logical_shape),
            ),
        )

        metadata = read_gguf_tensor_meta(str(path))
        loaded = dict(gguf_weights_iterator(str(path), metadata))["vision.weight"]

        self.assertTrue(metadata["vision.weight"].dequantize_on_load)
        self.assertEqual(loaded.dtype, torch.bfloat16)
        self.assertEqual(tuple(loaded.shape), (2, 384))

    def test_parameter_mapping_retains_checkpoint_lookup(self):
        meta = GGUFTensorMeta(
            ggml_type=int(_Q4_K),
            logical_shape=(4, 512),
            stored_shape=(4, 288),
            stored_dtype=torch.uint8,
            param_name="visual.block.qkv.qweight",
        )

        remapped = remap_gguf_tensor_meta(
            {"visual.block.qkv.weight": meta},
            lambda name: "model.visual.block.qkv_proj.weight",
        )

        self.assertIs(
            remapped["visual.block.qkv.weight"],
            remapped["model.visual.block.qkv_proj.weight"],
        )
        self.assertEqual(
            remapped["visual.block.qkv.weight"].param_name,
            "model.visual.block.qkv_proj.qweight",
        )

    def test_unquantized_layout_matches_logical_shape(self):
        out_features, in_features = 3, 8
        payload = np.zeros((out_features, in_features), dtype=np.float32).tobytes()
        path = self.tmp / "f32.gguf"
        _write_gguf(path, [("w.weight", [in_features, out_features], _F32, payload)])

        meta = read_gguf_tensor_meta(str(path))["w.weight"]
        self.assertFalse(meta.is_quantized)
        self.assertEqual(meta.logical_shape, (out_features, in_features))
        self.assertEqual(meta.stored_shape, (out_features, in_features))
        self.assertEqual(meta.stored_dtype, torch.float32)
        self.assertEqual(meta.param_name, "w.weight")

    def test_pruned_adaln_curve_shape_is_available_before_model_init(self):
        grid, width = 1025, 8
        path = self.tmp / "pruned.gguf"
        _write_gguf(
            path,
            [
                (
                    "adaln_t_table",
                    [width, grid],
                    _F32,
                    bytes(grid * width * 4),
                )
            ],
        )

        metadata = read_gguf_tensor_meta(str(path))["adaln_t_table"]

        self.assertEqual(metadata.logical_shape, (grid, width))
        self.assertFalse(metadata.is_quantized)

    def test_non_block_aligned_inner_dim_is_rejected(self):
        """A row that is not a whole number of blocks must not load.

        gguf-py validates this first, so the message comes from there rather
        than from read_gguf_tensor_meta's own guard; either way the invariant
        row_bytes depends on is enforced.
        """
        # 100 is not a multiple of the Q4_K block size (256).
        path = self.tmp / "bad.gguf"
        _write_gguf(path, [("w.weight", [100, 2], _Q4_K, bytes(64))])
        with self.assertRaisesRegex(ValueError, "not a multiple of.*block size"):
            read_gguf_tensor_meta(str(path))

    def test_super_block_element_count_is_enforced(self):
        """IQ4_NL has 32-element blocks but a 256-element super-block kernel with
        no bounds check, so a tensor that is not a whole number of super blocks
        would read or write past the buffer."""
        _IQ4_NL, block, type_size = 20, 32, 18
        # in=1440 is a multiple of 32 (so the row check passes) and out=4 makes
        # numel=5760, which is not a multiple of 256.
        out_features, in_features = 4, 1440
        row_bytes = in_features // block * type_size
        path = self.tmp / "iq4nl.gguf"
        _write_gguf(
            path,
            [
                (
                    "w.weight",
                    [in_features, out_features],
                    _IQ4_NL,
                    bytes(row_bytes * out_features),
                )
            ],
        )
        with self.assertRaisesRegex(ValueError, "super\\s+blocks"):
            read_gguf_tensor_meta(str(path))

    def test_standard_quant_type_does_not_require_super_block_alignment(self):
        """Q4_0 has native MMVQ/MMQ kernels, so 256 must not be required."""
        _Q4_0, block, type_size = 2, 32, 18
        out_features, in_features = 1, 32  # numel 32: not a super block
        row_bytes = in_features // block * type_size
        path = self.tmp / "q40.gguf"
        _write_gguf(
            path,
            [
                (
                    "w.weight",
                    [in_features, out_features],
                    _Q4_0,
                    bytes(row_bytes * out_features),
                )
            ],
        )
        meta = read_gguf_tensor_meta(str(path))["w.weight"]
        self.assertEqual(meta.stored_shape, (out_features, row_bytes))

    def test_bf16_is_reinterpreted_not_cast(self):
        """gguf-py returns BF16 as raw bytes; a cast would corrupt the values."""
        values = torch.tensor([1.0, -2.5, 3.75], dtype=torch.bfloat16)
        payload = values.view(torch.uint8).numpy().tobytes()
        path = self.tmp / "bf16.gguf"
        _write_gguf(path, [("norm.weight", [3], _BF16, payload)])

        meta = read_gguf_tensor_meta(str(path))
        loaded = dict(gguf_weights_iterator(str(path), meta))["norm.weight"]
        self.assertEqual(loaded.dtype, torch.bfloat16)
        torch.testing.assert_close(loaded, values)

    def test_iterator_yields_stored_shapes(self):
        out_features, in_features = 2, 256
        row_bytes = in_features // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE
        payload = bytes(range(row_bytes)) * out_features
        path = self.tmp / "iter.gguf"
        _write_gguf(path, [("w.weight", [in_features, out_features], _Q4_K, payload)])

        meta = read_gguf_tensor_meta(str(path))
        loaded = dict(gguf_weights_iterator(str(path), meta))["w.qweight"]
        self.assertEqual(loaded.dtype, torch.uint8)
        self.assertEqual(tuple(loaded.shape), (out_features, row_bytes))

    def test_swapped_endian_file_is_rejected(self):
        """A quantized block embeds its scales, so a swapped file cannot just be
        byte-swapped whole; refuse it instead of dequantizing garbage."""
        if sys.byteorder != "little":
            self.skipTest("test builds a big-endian file to be the swapped one")
        path = self.tmp / "be.gguf"
        _write_gguf(path, [("w.weight", [4], _F32, bytes(16))], byte_order=">")

        with self.assertRaisesRegex(ValueError, "opposite byte order"):
            read_gguf_tensor_meta(str(path))

    def test_truncated_file_names_the_likely_cause(self):
        """An interrupted download is common for a multi-GiB file; the bare
        reshape error gguf-py raises reads like a layout bug instead."""
        row_bytes = 256 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE
        full = self.tmp / "full.gguf"
        _write_gguf(full, [("w.weight", [256, 4], _Q4_K, bytes(row_bytes * 4))])
        # Keep the header, drop most of the tensor data.
        cut = self.tmp / "cut.gguf"
        cut.write_bytes(full.read_bytes()[: -row_bytes * 3])

        with self.assertRaisesRegex(ValueError, "incomplete or\\s+corrupt download"):
            read_gguf_tensor_meta(str(cut))

    def test_is_gguf_file_detects_by_magic(self):
        path = self.tmp / "no-suffix.bin"
        _write_gguf(path, [("w.weight", [4], _F32, bytes(16))])
        self.assertTrue(check_gguf_file(str(path)))
        other = self.tmp / "other.bin"
        other.write_bytes(b"NOTGGUF")
        self.assertFalse(check_gguf_file(str(other)))
        self.assertFalse(check_gguf_file(str(self.tmp / "missing.gguf")))

    def test_quantized_non_linear_tensor_is_rejected(self):
        path = self.tmp / "bad-norm.gguf"
        _write_gguf(path, [("norm.weight", [256], _Q4_K, bytes(144))])

        with self.assertRaisesRegex(ValueError, "only for 2D linear"):
            read_gguf_tensor_meta(str(path))


class TestGGUFQuantMethodSelection(unittest.TestCase):
    def _config(self, **metas):
        return GGUFConfig(gguf_file="/dev/null", tensor_meta=dict(metas))

    def _meta(self, ggml_type, out_features, in_features, stored_shape=None):
        return GGUFTensorMeta(
            ggml_type=ggml_type,
            logical_shape=(out_features, in_features),
            stored_shape=stored_shape or (out_features, in_features),
            stored_dtype=(
                torch.float32 if ggml_type in UNQUANTIZED_TYPES else torch.uint8
            ),
            param_name=("w.weight" if ggml_type in UNQUANTIZED_TYPES else "w.qweight"),
        )

    def test_quantized_layer_gets_gguf_method(self):
        config = self._config(**{"w.weight": self._meta(_Q4_K, 4, 512, (4, 288))})
        layer = ReplicatedLinear(512, 4, bias=False, quant_config=config, prefix="w")
        self.assertIsInstance(layer.quant_method, GGUFLinearMethod)
        self.assertEqual(layer.qweight.dtype, torch.uint8)
        self.assertEqual(tuple(layer.qweight.shape), (4, 288))
        self.assertEqual(layer.quant_method.weight_type, _Q4_K)

    def test_unquantized_layer_falls_back(self):
        """H3 keeps its FP32 projections unquantized inside the same file."""
        config = self._config(**{"w.weight": self._meta(_F32, 4, 8)})
        layer = ReplicatedLinear(8, 4, bias=False, quant_config=config, prefix="w")
        self.assertIsInstance(layer.quant_method, UnquantizedLinearMethod)

    def test_missing_tensor_fails_fast(self):
        config = self._config()
        with self.assertRaisesRegex(ValueError, "no weight in the GGUF checkpoint"):
            ReplicatedLinear(8, 4, bias=False, quant_config=config, prefix="absent")

    def test_shape_mismatch_fails_fast(self):
        config = self._config(**{"w.weight": self._meta(_Q4_K, 8, 512, (8, 288))})
        with self.assertRaisesRegex(ValueError, "logical shape"):
            ReplicatedLinear(512, 4, bias=False, quant_config=config, prefix="w")

    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.gguf.dequantize_gguf_weight"
    )
    def test_apply_reuses_srt_dequantization(self, dequantize):
        config = self._config(**{"w.weight": self._meta(_Q4_K, 4, 512, (4, 288))})
        layer = ReplicatedLinear(512, 4, bias=False, quant_config=config, prefix="w")
        dequantize.return_value = torch.ones(4, 512)

        output, _ = layer(torch.ones(2, 4, 512))

        dequantize.assert_called_once_with(layer.qweight, _Q4_K, torch.float32)
        self.assertEqual(tuple(output.shape), (2, 4, 4))
        torch.testing.assert_close(output, torch.full_like(output, 512.0))


class TestGGUFTensorParallelLoading(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(world_size=2, rank_in_group=1)
        self.meta = GGUFTensorMeta(
            ggml_type=int(_Q4_K),
            logical_shape=(8, 512),
            stored_shape=(8, 288),
            stored_dtype=torch.uint8,
            param_name="w.qweight",
        )
        self.config = GGUFConfig("/dev/null", {"w.weight": self.meta})
        values = torch.arange(8 * 288, dtype=torch.int64).remainder(251)
        self.loaded = values.to(torch.uint8).reshape(8, 288)

    def test_column_parallel_slices_output_rows(self):
        layer = ColumnParallelLinear(
            512,
            8,
            bias=False,
            quant_config=self.config,
            prefix="w",
            tp_group=self.group,
        )

        layer.weight_loader(layer.qweight, self.loaded)

        torch.testing.assert_close(layer.qweight, self.loaded[4:])

    def test_row_parallel_slices_packed_input_blocks(self):
        layer = RowParallelLinear(
            512,
            8,
            bias=False,
            quant_config=self.config,
            prefix="w",
            tp_group=self.group,
        )

        layer.weight_loader(layer.qweight, self.loaded)

        torch.testing.assert_close(layer.qweight, self.loaded[:, 144:])

    def test_merged_column_parallel_slices_each_output_group(self):
        layer = MergedColumnParallelLinear(
            512,
            [4, 4],
            bias=False,
            quant_config=self.config,
            prefix="w",
            tp_group=self.group,
        )

        layer.weight_loader(layer.qweight, self.loaded)

        expected = torch.cat((self.loaded[2:4], self.loaded[6:8]))
        torch.testing.assert_close(layer.qweight, expected)

    def test_row_parallel_rejects_unaligned_partition(self):
        metadata = GGUFTensorMeta(
            ggml_type=int(_Q4_K),
            logical_shape=(8, 256),
            stored_shape=(8, 144),
            stored_dtype=torch.uint8,
            param_name="w.qweight",
        )
        config = GGUFConfig("/dev/null", {"w.weight": metadata})

        with self.assertRaisesRegex(ValueError, "not aligned"):
            RowParallelLinear(
                256,
                8,
                bias=False,
                quant_config=config,
                prefix="w",
                tp_group=self.group,
            )


class TestGGUFIncompatibleOptions(unittest.TestCase):
    """Combinations that cannot work must fail at startup, not mid-run."""

    class Model:
        param_names_mapping = {}
        packed_modules_mapping = None

    class DequantizeOnLoadModel(Model):
        gguf_dequantize_prefixes = ("w.", "plain.")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.gguf = self.tmp / "t.gguf"
        _write_gguf(self.gguf, [("w.weight", [8, 2], _F32, bytes(64))])

    def _resolve(self, **overrides):
        """Resolve with CUDA mocked in, so each test exercises its own guard.

        These are CPU-only tests; without the mock the CUDA guard fires first
        and every case would report the wrong reason.
        """
        from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
            _resolve_gguf_quant_load_spec,
        )

        server_args = Mock()
        server_args.tp_size = 1
        server_args.use_fsdp_inference = False
        server_args.lora_path = None
        server_args.minimax_h3_adaln_online = False
        server_args.minimax_h3_adaln_cache_path = None
        server_args.quantization = None
        server_args.nunchaku_config = None
        for key, value in overrides.items():
            setattr(server_args, key, value)
        with patch(
            "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
        ) as platform:
            platform.is_cuda.return_value = True
            platform.is_mps.return_value = False
            return _resolve_gguf_quant_load_spec(
                gguf_file=str(self.gguf),
                server_args=server_args,
                model_cls=self.Model,
            )

    def test_accepts_tp_without_fsdp(self):
        spec = self._resolve(tp_size=2)
        self.assertEqual(spec.gguf_file, str(self.gguf))
        self.assertEqual(spec.safetensors_list, [])
        # Each tensor keeps its checkpoint dtype rather than a single cast.
        self.assertIsNone(spec.param_dtype)

    def test_rejects_non_cuda_or_mps_platform(self):
        """Fail before reading a multi-GiB checkpoint, not at the first linear."""
        from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
            _resolve_gguf_quant_load_spec,
        )

        server_args = Mock()
        server_args.tp_size = 1
        server_args.use_fsdp_inference = False
        server_args.lora_path = None
        server_args.minimax_h3_adaln_online = False
        server_args.minimax_h3_adaln_cache_path = None
        server_args.quantization = None
        server_args.nunchaku_config = None
        with patch(
            "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
        ) as platform:
            platform.is_cuda.return_value = False
            platform.is_mps.return_value = False
            platform.device_type = "rocm"
            with self.assertRaisesRegex(ValueError, "CUDA or Apple MPS.*rocm"):
                _resolve_gguf_quant_load_spec(
                    gguf_file=str(self.gguf),
                    server_args=server_args,
                    model_cls=self.Model,
                )

    def test_accepts_mps_platform_for_supported_types(self):
        from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
            _resolve_gguf_quant_load_spec,
        )

        for ggml_type, in_features in (
            (WeightType.Q8_0, 32),
            (WeightType.Q4_0, 32),
            (WeightType.Q4_K, 256),
            (WeightType.Q6_K, 256),
        ):
            with self.subTest(weight_type=ggml_type.name):
                block_size, type_size = gguf.GGML_QUANT_SIZES[ggml_type]
                row_bytes = in_features // block_size * type_size
                path = self.tmp / f"{ggml_type.name.lower()}.gguf"
                _write_gguf(
                    path,
                    [
                        (
                            "w.weight",
                            [in_features, 2],
                            int(ggml_type),
                            bytes(2 * row_bytes),
                        )
                    ],
                )
                server_args = Mock(
                    tp_size=1,
                    use_fsdp_inference=False,
                    lora_path=None,
                    minimax_h3_adaln_online=False,
                    minimax_h3_adaln_cache_path=None,
                    quantization=None,
                    nunchaku_config=None,
                )
                with patch(
                    "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
                ) as platform:
                    platform.is_cuda.return_value = False
                    platform.is_mps.return_value = True
                    platform.device_type = "mps"
                    spec = _resolve_gguf_quant_load_spec(
                        gguf_file=str(path),
                        server_args=server_args,
                        model_cls=self.Model,
                    )
                self.assertEqual(spec.gguf_file, str(path))

    def test_mps_rejects_unsupported_gguf_type_at_spec_resolution(self):
        from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
            _resolve_gguf_quant_load_spec,
        )

        block_size, type_size = gguf.GGML_QUANT_SIZES[WeightType.IQ4_NL]
        row_bytes = 256 // block_size * type_size
        path = self.tmp / "iq4nl_mps.gguf"
        _write_gguf(
            path,
            [
                ("w.weight", [256, 2], int(WeightType.IQ4_NL), bytes(2 * row_bytes)),
                (
                    "plain.weight",
                    [256, 2],
                    int(WeightType.IQ4_NL),
                    bytes(2 * row_bytes),
                ),
            ],
        )
        server_args = Mock(
            tp_size=1,
            use_fsdp_inference=False,
            lora_path=None,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            quantization=None,
            nunchaku_config=None,
        )
        with patch(
            "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
        ) as platform:
            platform.is_cuda.return_value = False
            platform.is_mps.return_value = True
            platform.device_type = "mps"
            with self.assertRaisesRegex(ValueError, "IQ4_NL.*mps"):
                _resolve_gguf_quant_load_spec(
                    gguf_file=str(path),
                    server_args=server_args,
                    model_cls=self.Model,
                )
            # Tensors marked dequantize_on_load stay unpacked in BF16 and are allowed.
            spec = _resolve_gguf_quant_load_spec(
                gguf_file=str(path),
                server_args=server_args,
                model_cls=self.DequantizeOnLoadModel,
            )
            self.assertEqual(spec.gguf_file, str(path))

    def test_rejects_fsdp_when_this_component_is_fsdp_managed(self):
        server_args_kwargs = {"use_fsdp_inference": True}
        with self.assertRaisesRegex(ValueError, "FSDP"):
            self._resolve(**server_args_kwargs)

    def test_allows_global_fsdp_when_this_component_is_offloaded(self):
        """FSDP is per component: an offloaded transformer is never sharded.

        Rejecting on the global flag would block FSDP on other resident
        components for no reason.
        """
        from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
            _resolve_gguf_quant_load_spec,
        )

        server_args = Mock()
        server_args.tp_size = 1
        server_args.use_fsdp_inference = True
        # ...but not for this component.
        server_args.should_use_fsdp_for_component.return_value = False
        server_args.lora_path = None
        server_args.minimax_h3_adaln_online = False
        server_args.minimax_h3_adaln_cache_path = None
        server_args.quantization = None
        server_args.nunchaku_config = None
        with patch(
            "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
        ) as platform:
            platform.is_cuda.return_value = True
            spec = _resolve_gguf_quant_load_spec(
                gguf_file=str(self.gguf),
                server_args=server_args,
                model_cls=type(
                    "Model",
                    (),
                    {"packed_modules_mapping": None, "param_names_mapping": {}},
                ),
                component_name="transformer",
            )
        self.assertEqual(spec.gguf_file, str(self.gguf))
        server_args.should_use_fsdp_for_component.assert_called_once_with("transformer")

    def test_rejects_quantization_gguf_flag(self):
        """The file selects GGUF; the flag would be a second, silent selector."""
        with self.assertRaisesRegex(ValueError, "not\\s+`--quantization gguf`"):
            self._resolve(quantization="gguf")

    def test_rejects_conflicting_quantization_flag(self):
        """--quantization fp8 with a GGUF file must not be silently dropped."""
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self._resolve(quantization="fp8")

    def test_rejects_svdquant(self):
        """Nunchaku shares --transformer-weights-path; a silent drop is worse."""
        with self.assertRaisesRegex(ValueError, "svdquant"):
            self._resolve(nunchaku_config=object())

    def test_rejects_lora(self):
        with self.assertRaisesRegex(ValueError, "LoRA"):
            self._resolve(lora_path="some/adapter")

    def test_rejects_h3_adaln_online(self):
        with self.assertRaisesRegex(ValueError, "adaln-online"):
            self._resolve(minimax_h3_adaln_online=True)

    def test_rejects_h3_adaln_cache(self):
        with self.assertRaisesRegex(ValueError, "adaln-cache-path"):
            self._resolve(minimax_h3_adaln_cache_path="/tmp/cache.safetensors")


class TestGGUFKeyFilter(unittest.TestCase):
    def test_key_filter_matches_checkpoint_names(self):
        """The filter sees checkpoint names, like the safetensors iterator."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "f.gguf"
        row_bytes = 256 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE
        _write_gguf(
            path,
            [
                ("keep.weight", [256, 1], _Q4_K, bytes(row_bytes)),
                ("drop.weight", [256, 1], _Q4_K, bytes(row_bytes)),
            ],
        )
        meta = read_gguf_tensor_meta(str(path))
        loaded = dict(
            gguf_weights_iterator(
                str(path), meta, key_filter=lambda name: name.startswith("keep")
            )
        )
        # Filtered on the checkpoint name, yielded under the param name.
        self.assertEqual(sorted(loaded), ["keep.qweight"])


class TestGGUFPreDownloadValidation(unittest.TestCase):
    """A Hub reference must be rejected before it is fetched."""

    def test_hub_reference_is_recognized_without_io(self):
        self.assertTrue(names_gguf_checkpoint("owner/repo:Q4_K_M"))
        self.assertTrue(names_gguf_checkpoint("owner/repo/sub/model.gguf"))
        self.assertFalse(names_gguf_checkpoint("owner/repo"))
        self.assertFalse(names_gguf_checkpoint("owner/repo/model.safetensors"))
        self.assertFalse(names_gguf_checkpoint(""))
        # A local safetensors override must keep taking the safetensors path.
        self.assertFalse(names_gguf_checkpoint("/models/transformer.safetensors"))

    def test_missing_local_path_is_not_sent_to_the_hub(self):
        """A typo'd local path must report itself, not become a repo lookup.

        Recognition must not depend on directory depth: /a/x.gguf and
        /a/b/c/x.gguf are both local paths.
        """
        from sglang.multimodal_gen.runtime.loader import transformer_load_utils

        server_args = Mock(
            transformer_weights_path="/models/missing.gguf",
            revision=None,
            tp_size=1,
            use_fsdp_inference=False,
            lora_path=None,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            quantization=None,
            nunchaku_config=None,
        )
        with (
            patch.object(
                transformer_load_utils, "resolve_hf_gguf_reference"
            ) as resolve,
            patch.object(transformer_load_utils, "current_platform") as platform,
            self.assertRaisesRegex(ValueError, "/models/missing.gguf"),
        ):
            platform.is_cuda.return_value = True
            transformer_load_utils.resolve_transformer_gguf_to_load(server_args)
        resolve.assert_not_called()

    def test_home_relative_path_is_expanded(self):
        """A `~` can arrive unexpanded from a config file or quoted argument."""
        import os

        from sglang.multimodal_gen.runtime.loader import transformer_load_utils

        # Put a real GGUF where an unexpanded "~" would miss it.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "home"
        (home / "models").mkdir(parents=True)
        real = home / "models" / "h3.gguf"
        _write_gguf(real, [("w.weight", [4], _F32, bytes(16))])

        server_args = Mock()
        server_args.transformer_weights_path = "~/models/h3.gguf"
        server_args.revision = None
        server_args.tp_size = 1
        server_args.use_fsdp_inference = False
        server_args.lora_path = None
        server_args.minimax_h3_adaln_online = False
        server_args.minimax_h3_adaln_cache_path = None
        server_args.quantization = None
        server_args.nunchaku_config = None

        with (
            patch.dict(os.environ, {"HOME": str(home)}),
            patch.object(transformer_load_utils, "current_platform") as platform,
        ):
            platform.is_cuda.return_value = True
            resolved = transformer_load_utils.resolve_transformer_gguf_to_load(
                server_args
            )
        self.assertEqual(resolved, str(real))

    def test_revision_is_forwarded_to_the_hub_resolver(self):
        """--revision must pin the GGUF download, not be silently dropped."""
        from sglang.multimodal_gen.runtime.loader import transformer_load_utils

        server_args = Mock()
        server_args.transformer_weights_path = "owner/repo:Q4_K_M"
        server_args.revision = "abc123"
        server_args.tp_size = 1
        server_args.use_fsdp_inference = False
        server_args.lora_path = None
        server_args.minimax_h3_adaln_online = False
        server_args.minimax_h3_adaln_cache_path = None
        server_args.quantization = None
        server_args.nunchaku_config = None

        with (
            patch.object(
                transformer_load_utils, "resolve_hf_gguf_reference", return_value=None
            ) as resolve,
            patch.object(transformer_load_utils, "current_platform") as platform,
        ):
            platform.is_cuda.return_value = True
            # Resolution returns None, so the override itself is checked and
            # rejected as a non-file; the call arguments are what matters here.
            with self.assertRaises(ValueError):
                transformer_load_utils.resolve_transformer_gguf_to_load(server_args)
            resolve.assert_called_once_with("owner/repo:Q4_K_M", revision="abc123")

    def test_unsupported_config_rejected_before_download(self):
        from sglang.multimodal_gen.runtime.loader import transformer_load_utils

        server_args = Mock()
        # A Hub reference: resolving it would download the whole checkpoint.
        server_args.transformer_weights_path = "owner/repo:Q4_K_M"
        server_args.tp_size = 1
        server_args.use_fsdp_inference = True
        server_args.lora_path = None
        server_args.minimax_h3_adaln_online = False
        server_args.minimax_h3_adaln_cache_path = None
        server_args.quantization = None
        server_args.nunchaku_config = None

        with (
            patch.object(
                transformer_load_utils, "resolve_hf_gguf_reference"
            ) as resolve,
            patch.object(transformer_load_utils, "current_platform") as platform,
        ):
            platform.is_cuda.return_value = True
            with self.assertRaisesRegex(ValueError, "FSDP"):
                transformer_load_utils.resolve_transformer_gguf_to_load(server_args)
            resolve.assert_not_called()


class TestGGUFRejectsLoraConversion(unittest.TestCase):
    """The dynamic set_lora path must refuse before replacing any layer."""

    def _pipeline_with(self, layer):
        from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
            LoRAPipeline,
        )

        transformer = torch.nn.Module()
        transformer.add_module("blocks", torch.nn.Module())
        transformer.blocks.add_module("attn", torch.nn.Module())
        transformer.blocks.attn.add_module("qkv_proj", layer)

        # LoRAPipeline is abstract; the guard only needs `modules` and
        # `is_target_layer`, so a minimal concrete subclass keeps the test on
        # the real method rather than a copy of it.
        class _Pipeline(LoRAPipeline):
            def create_pipeline_stages(self, *args, **kwargs):
                raise NotImplementedError

        pipeline = _Pipeline.__new__(_Pipeline)
        pipeline.modules = {"transformer": transformer}
        pipeline.lora_initialized = False
        pipeline.is_target_layer = lambda name: name.endswith("qkv_proj")
        return pipeline

    def _gguf_like_layer(self):
        layer = torch.nn.Module()
        # uint8 cannot require grad, which is why GGUFLinearMethod passes
        # requires_grad=False when it registers the real parameter.
        layer.register_parameter(
            "qweight",
            torch.nn.Parameter(
                torch.zeros(4, 8, dtype=torch.uint8), requires_grad=False
            ),
        )
        return layer

    def _plain_layer(self):
        layer = torch.nn.Module()
        layer.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, 8)))
        return layer

    def test_packed_weights_are_rejected(self):
        pipeline = self._pipeline_with(self._gguf_like_layer())
        with self.assertRaisesRegex(ValueError, "LoRA is not supported"):
            pipeline._reject_lora_on_packed_weights()
        # Nothing was converted, so a later retry on an unquantized model works.
        self.assertFalse(pipeline.lora_initialized)

    def test_plain_weights_are_accepted(self):
        pipeline = self._pipeline_with(self._plain_layer())
        pipeline._reject_lora_on_packed_weights()

    def test_rejects_while_still_offloaded(self):
        """The check must not need the weights materialized.

        Layerwise offload swaps `.data` for a 1-element placeholder but keeps the
        Parameter and its name, so the guard can run before offload is disabled --
        which is the point: disabling it would materialize the whole DiT first.
        """
        layer = self._gguf_like_layer()
        layer.qweight.data = torch.empty((1,), dtype=torch.uint8)
        pipeline = self._pipeline_with(layer)
        with self.assertRaisesRegex(ValueError, "LoRA is not supported"):
            pipeline._reject_lora_on_packed_weights()

    def test_set_lora_rejects_before_disabling_offload(self):
        """Ordering matters: disabling offload first would OOM a memory-limited
        deployment instead of returning the unsupported-LoRA error."""
        from unittest.mock import MagicMock

        pipeline = self._pipeline_with(self._gguf_like_layer())
        pipeline._resolve_lora_merge_mode = lambda *a, **k: "auto"
        pipeline._normalize_lora_params = lambda *a, **k: (
            ["n"],
            ["p"],
            [1.0],
            ["all"],
            [None],
        )
        entered = MagicMock(
            side_effect=AssertionError("offload was disabled before the check")
        )
        pipeline._temporarily_disable_offload = entered

        with self.assertRaisesRegex(ValueError, "LoRA is not supported"):
            pipeline.set_lora("n", lora_path="p")
        entered.assert_not_called()


class TestQwenImage21GGUF(unittest.TestCase):
    """Community Qwen-Image 2.1 GGUFs also quantize the DiT's plain nn.Linear layers."""

    def test_plain_linears_dequantize_while_block_linears_stay_packed(self):
        """A packed `modulation.1.qweight` has no nn.Linear to land in and failed the load."""
        payload = bytes(4 * 512 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE)
        server_args = Mock(
            use_fsdp_inference=False,
            lora_path=None,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            quantization=None,
            nunchaku_config=None,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
            ) as platform,
        ):
            path = str(Path(tmp) / "qwen21.gguf")
            _write_gguf(
                Path(path),
                [
                    ("modulation.1.weight", [512, 4], _Q4_K, payload),
                    ("transformer_blocks.0.attn.to_q.weight", [512, 4], _Q4_K, payload),
                ],
            )
            platform.is_cuda.return_value = True
            spec = _resolve_gguf_quant_load_spec(
                gguf_file=path,
                server_args=server_args,
                model_cls=QwenImage21Transformer2DModel,
            )
            loaded = dict(gguf_weights_iterator(path, spec.quant_config.tensor_meta))

        self.assertEqual(loaded["modulation.1.weight"].dtype, torch.bfloat16)
        self.assertIn("transformer_blocks.0.attn.to_q.qweight", loaded)

    def test_comfyui_loader_dequantizes_plain_linear_prefixes_on_mps(self):
        """ComfyUI GGUF loading must pass gguf_dequantize_prefixes like native loading."""
        from sglang.multimodal_gen.runtime.loader.comfyui_checkpoints.spec import (
            _load_comfyui_gguf_transformer,
            get_comfyui_checkpoint_spec,
        )

        iq_block, iq_type_size = gguf.GGML_QUANT_SIZES[WeightType.IQ4_NL]
        iq_payload = bytes(4 * 256 // iq_block * iq_type_size)
        q4k_payload = bytes(4 * 512 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE)
        server_args = Mock(
            tp_size=1,
            use_fsdp_inference=False,
            lora_path=None,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            quantization=None,
            nunchaku_config=None,
            hsdp_replicate_dim=1,
            hsdp_shard_dim=1,
            pin_cpu_memory=False,
        )
        server_args.should_start_component_on_cpu.return_value = True
        server_args.should_use_fsdp_for_component.return_value = False
        spec = get_comfyui_checkpoint_spec("QwenImage21Pipeline")
        self.assertIsNotNone(spec)

        mps_platform = Mock()
        mps_platform.is_cuda.return_value = False
        mps_platform.is_mps.return_value = True
        mps_platform.device_type = "mps"
        mps_platform.device_name = "mps"

        captured: dict[str, object] = {}

        def _fake_load(**kwargs):
            captured["quant_config"] = kwargs["init_params"]["quant_config"]
            captured["weights"] = dict(kwargs["weights_iterator"])
            return Mock()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "sglang.multimodal_gen.runtime.loader.comfyui_checkpoints.spec.current_platform",
                mps_platform,
            ),
            patch(
                "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform",
                mps_platform,
            ),
            patch(
                "sglang.multimodal_gen.runtime.loader.comfyui_checkpoints.spec.get_local_torch_device",
                return_value=torch.device("cpu"),
            ),
            patch(
                "sglang.multimodal_gen.runtime.loader.comfyui_checkpoints.spec.maybe_load_fsdp_model",
                side_effect=_fake_load,
            ),
        ):
            ok_path = str(Path(tmp) / "qwen21_comfy_ok.gguf")
            _write_gguf(
                Path(ok_path),
                [
                    (
                        "time_text_embed.timestep_embedder.linear_1.weight",
                        [256, 4],
                        int(WeightType.IQ4_NL),
                        iq_payload,
                    ),
                    (
                        "transformer_blocks.0.attn.to_q.weight",
                        [512, 4],
                        _Q4_K,
                        q4k_payload,
                    ),
                ],
            )
            _load_comfyui_gguf_transformer(
                model_cls=QwenImage21Transformer2DModel,
                dit_config=QwenImage21DitConfig(),
                gguf_file=ok_path,
                server_args=server_args,
                mapping={},
                spec=spec,
            )

            quant_config = captured["quant_config"]
            plain_meta = quant_config.tensor_meta[
                "time_text_embed.timestep_embedder.linear_1.weight"
            ]
            self.assertTrue(plain_meta.dequantize_on_load)
            self.assertFalse(plain_meta.is_packed)
            self.assertTrue(
                quant_config.tensor_meta[
                    "transformer_blocks.0.attn.to_q.weight"
                ].is_packed
            )
            self.assertEqual(
                captured["weights"][
                    "time_text_embed.timestep_embedder.linear_1.weight"
                ].dtype,
                torch.bfloat16,
            )

            bad_path = str(Path(tmp) / "qwen21_comfy_bad.gguf")
            _write_gguf(
                Path(bad_path),
                [
                    (
                        "transformer_blocks.0.attn.to_q.weight",
                        [256, 4],
                        int(WeightType.IQ4_NL),
                        iq_payload,
                    ),
                ],
            )
            with self.assertRaisesRegex(ValueError, "IQ4_NL.*mps"):
                _load_comfyui_gguf_transformer(
                    model_cls=QwenImage21Transformer2DModel,
                    dit_config=QwenImage21DitConfig(),
                    gguf_file=bad_path,
                    server_args=server_args,
                    mapping={},
                    spec=spec,
                )

    def test_every_plain_linear_is_covered_by_dequantize_prefixes(self):
        """A new nn.Linear outside the blocks must also join gguf_dequantize_prefixes."""
        config = QwenImage21DitConfig(arch_config=QwenImage21ArchConfig(num_layers=0))
        with torch.device("meta"):
            model = QwenImage21Transformer2DModel(config, {})
        prefixes = QwenImage21Transformer2DModel.gguf_dequantize_prefixes

        for name, module in model.named_modules():
            if type(module) is torch.nn.Linear:
                self.assertTrue(f"{name}.weight".startswith(prefixes), name)

    def test_qkv_packing_skips_gguf_projections(self):
        """GGUF projections register only `qweight`; reading `.weight` crashed post-load."""
        meta = GGUFTensorMeta(
            ggml_type=int(_Q4_K),
            logical_shape=(4, 512),
            stored_shape=(4, 288),
            stored_dtype=torch.uint8,
            param_name="w.qweight",
        )
        config = GGUFConfig("/dev/null", {"w.weight": meta})
        projection = ReplicatedLinear(
            512, 4, bias=False, quant_config=config, prefix="w"
        )
        attention = SimpleNamespace(to_q=projection, to_k=projection, to_v=projection)

        self.assertIsNone(QwenImage21Attention.packed_qkv_weight(attention))


class TestWanVideoGGUF(unittest.TestCase):
    """Community Wan2.1 GGUF checkpoints use official/ComfyUI tensor names."""

    def test_official_wan_names_map_and_patch_embedding_stays_idempotent(self):
        row_bytes = 512 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE
        q_payload = bytes(4 * row_bytes)
        vec_payload = np.zeros((4,), dtype=np.float32).tobytes()
        f32_2d = np.zeros((2, 4), dtype=np.float32).tobytes()
        server_args = Mock(
            tp_size=1,
            use_fsdp_inference=False,
            lora_path=None,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            quantization=None,
            nunchaku_config=None,
        )
        arch_config = WanVideoArchConfig()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
            ) as platform,
        ):
            path = str(Path(tmp) / "wan.gguf")
            _write_gguf(
                Path(path),
                [
                    ("patch_embedding.weight", [4], _F32, vec_payload),
                    ("text_embedding.0.weight", [512, 4], _Q4_K, q_payload),
                    ("blocks.0.self_attn.q.weight", [512, 4], _Q4_K, q_payload),
                    ("blocks.0.cross_attn.k.weight", [512, 4], _Q4_K, q_payload),
                    ("blocks.0.ffn.0.weight", [512, 4], _Q4_K, q_payload),
                    ("blocks.0.modulation", [4, 2], _F32, f32_2d),
                    ("head.head.weight", [512, 4], _Q4_K, q_payload),
                    ("head.modulation", [4, 2], _F32, f32_2d),
                ],
            )
            platform.is_cuda.return_value = False
            platform.is_mps.return_value = True
            platform.device_type = "mps"
            spec = _resolve_gguf_quant_load_spec(
                gguf_file=path,
                server_args=server_args,
                model_cls=WanTransformer3DModel,
                arch_config=arch_config,
            )

        meta = spec.quant_config.tensor_meta
        self.assertEqual(
            meta["patch_embedding.weight"].param_name, "patch_embedding.proj.weight"
        )
        self.assertTrue(meta["text_embedding.0.weight"].dequantize_on_load)
        self.assertEqual(
            meta["text_embedding.0.weight"].param_name,
            "condition_embedder.text_embedder.fc_in.weight",
        )
        self.assertEqual(
            meta["blocks.0.self_attn.q.weight"].param_name,
            "blocks.0.to_q.qweight",
        )
        self.assertEqual(
            meta["blocks.0.cross_attn.k.weight"].param_name,
            "blocks.0.attn2.to_k.qweight",
        )
        self.assertEqual(
            meta["blocks.0.ffn.0.weight"].param_name,
            "blocks.0.ffn.fc_in.qweight",
        )
        self.assertEqual(
            meta["blocks.0.modulation"].param_name,
            "blocks.0.scale_shift_table",
        )
        self.assertEqual(meta["head.head.weight"].param_name, "proj_out.qweight")
        self.assertEqual(meta["head.modulation"].param_name, "scale_shift_table")

        map_fn = get_param_names_mapping(arch_config.param_names_mapping)
        self.assertEqual(
            map_fn("patch_embedding.proj.weight"),
            ("patch_embedding.proj.weight", None, None),
        )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform"
            ) as platform,
        ):
            normalized_path = str(Path(tmp) / "wan_normalized.gguf")
            _write_gguf(
                Path(normalized_path),
                [("patch_embedding.proj.weight", [4], _F32, vec_payload)],
            )
            platform.is_cuda.return_value = False
            platform.is_mps.return_value = True
            platform.device_type = "mps"
            normalized_spec = _resolve_gguf_quant_load_spec(
                gguf_file=normalized_path,
                server_args=server_args,
                model_cls=WanTransformer3DModel,
                arch_config=arch_config,
            )

        self.assertEqual(
            normalized_spec.quant_config.tensor_meta[
                "patch_embedding.proj.weight"
            ].param_name,
            "patch_embedding.proj.weight",
        )

    def test_i2v_block_construction_forwards_cross_attn_prefix(self):
        row_bytes = 256 // _Q4_K_BLOCK * _Q4_K_TYPE_SIZE
        q_payload = bytes(256 * row_bytes)
        f32_payload = np.zeros((256, 256), dtype=np.float32).tobytes()
        server_args = Mock(
            tp_size=1,
            use_fsdp_inference=False,
            lora_path=None,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            quantization=None,
            nunchaku_config=None,
        )
        arch_config = WanVideoArchConfig()
        mps_platform = SimpleNamespace(
            is_cuda=lambda: False,
            is_mps=lambda: True,
            is_cpu=lambda: False,
            device_type="mps",
            device_name="mps",
        )
        group = SimpleNamespace(world_size=1, rank_in_group=0)

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "wan_i2v.gguf")
            _write_gguf(
                Path(path),
                [
                    ("blocks.0.self_attn.q.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.self_attn.k.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.self_attn.v.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.self_attn.o.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.cross_attn.q.weight", [256, 256], _F32, f32_payload),
                    ("blocks.0.cross_attn.k.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.cross_attn.v.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.cross_attn.o.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.cross_attn.k_img.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.cross_attn.v_img.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.ffn.0.weight", [256, 256], _Q4_K, q_payload),
                    ("blocks.0.ffn.2.weight", [256, 256], _Q4_K, q_payload),
                ],
            )
            with (
                patch(
                    "sglang.multimodal_gen.runtime.loader.transformer_load_utils.current_platform",
                    mps_platform,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.quantization.gguf.current_platform",
                    mps_platform,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.wanvideo.get_tp_world_size",
                    return_value=1,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
                    return_value=group,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.wanvideo.USPAttention",
                    side_effect=lambda *args, **kwargs: torch.nn.Identity(),
                ),
            ):
                spec = _resolve_gguf_quant_load_spec(
                    gguf_file=path,
                    server_args=server_args,
                    model_cls=WanTransformer3DModel,
                    arch_config=arch_config,
                )
                with torch.device("meta"):
                    block = WanTransformerBlock(
                        dim=256,
                        ffn_dim=256,
                        num_heads=4,
                        cross_attn_norm=True,
                        added_kv_proj_dim=256,
                        supported_attention_backends=set(),
                        prefix="blocks.0",
                        quant_config=spec.quant_config,
                    )

        self.assertIsInstance(block.attn2, WanI2VCrossAttention)
        self.assertEqual(block.attn2.to_q.prefix, "blocks.0.attn2.to_q")
        self.assertIsInstance(block.attn2.to_q.quant_method, UnquantizedLinearMethod)
        for attr in ("to_k", "to_v", "to_out", "add_k_proj", "add_v_proj"):
            layer = getattr(block.attn2, attr)
            self.assertEqual(layer.prefix, f"blocks.0.attn2.{attr}")
            self.assertIsInstance(layer.quant_method, GGUFLinearMethod)

    def test_post_load_weights_skips_gguf_qkv_fusion(self):
        meta = GGUFTensorMeta(
            ggml_type=int(_Q4_K),
            logical_shape=(4, 512),
            stored_shape=(4, 288),
            stored_dtype=torch.uint8,
            param_name="w.qweight",
        )
        config = GGUFConfig("/dev/null", {"w.weight": meta})
        group = SimpleNamespace(world_size=1, rank_in_group=0)
        block = WanTransformerBlock.__new__(WanTransformerBlock)
        torch.nn.Module.__init__(block)
        block.qkv_fusable = False
        block.to_q = ColumnParallelLinear(
            512, 4, bias=False, quant_config=config, prefix="w", tp_group=group
        )
        block.to_k = ColumnParallelLinear(
            512, 4, bias=False, quant_config=config, prefix="w", tp_group=group
        )
        block.to_v = ColumnParallelLinear(
            512, 4, bias=False, quant_config=config, prefix="w", tp_group=group
        )

        model = WanTransformer3DModel.__new__(WanTransformer3DModel)
        torch.nn.Module.__init__(model)
        model.blocks = torch.nn.ModuleList([block])
        model.post_load_weights()
        self.assertFalse(block.qkv_fusable)


def _quantized(rows: torch.Tensor, ggml_type) -> bytes:
    import gguf

    return gguf.quantize(rows.float().numpy(), ggml_type).tobytes()


def _matrix_entry(name, rows: torch.Tensor, ggml_type):
    out_features, in_features = rows.shape
    if ggml_type == _F32:
        payload = rows.float().numpy().tobytes()
    else:
        payload = _quantized(rows, ggml_type)
    return (name, [in_features, out_features], int(ggml_type), payload)


def _decoded(rows: torch.Tensor, ggml_type) -> torch.Tensor:
    import gguf

    packed = np.frombuffer(_quantized(rows, ggml_type), dtype=np.uint8)
    return torch.from_numpy(
        gguf.dequantize(packed.reshape(rows.shape[0], -1), ggml_type)
    )


def _cpu_dequantize(qweight, weight_type, dtype):
    import gguf

    return torch.from_numpy(gguf.dequantize(qweight.numpy(), weight_type)).to(dtype)


class TestGGUFCommunityLayouts(unittest.TestCase):
    """Community GGUFs keep the tensor names of the checkpoint they came from."""

    _Q8_0 = WeightType.Q8_0
    _Q4_0 = WeightType.Q4_0

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        generator = torch.Generator().manual_seed(0)
        self.rand = lambda *shape: torch.randn(*shape, generator=generator)

    def _file(self, tensors):
        path = Path(self.tmp.name) / "model.gguf"
        _write_gguf(path, tensors)
        return str(path)

    def test_original_wan_names_reach_runtime_parameters(self):
        from sglang.multimodal_gen.configs.models.dits.wanvideo import (
            WanVideoArchConfig,
        )
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
        )

        modulation = self.rand(1, 6, 32)
        path = self._file(
            [
                _matrix_entry(
                    "blocks.0.self_attn.q.weight", self.rand(32, 32), self._Q8_0
                ),
                _matrix_entry(
                    "blocks.0.cross_attn.o.weight", self.rand(32, 32), self._Q8_0
                ),
                _matrix_entry("time_projection.1.weight", self.rand(64, 32), _F32),
                _matrix_entry("head.head.weight", self.rand(16, 32), _F32),
                (
                    "blocks.0.modulation",
                    [32, 6, 1],
                    int(_F32),
                    modulation.numpy().tobytes(),
                ),
            ]
        )
        layout = build_gguf_runtime_layout(
            path, WanVideoArchConfig().param_names_mapping
        )

        self.assertEqual(
            layout.tensor_meta["blocks.0.to_q.weight"].param_name,
            "blocks.0.to_q.qweight",
        )
        self.assertIn("blocks.0.attn2.to_out.weight", layout.tensor_meta)
        self.assertIn(
            "condition_embedder.time_modulation.linear.weight", layout.tensor_meta
        )
        self.assertIn("proj_out.weight", layout.tensor_meta)
        self.assertEqual(
            layout.tensor_meta["blocks.0.scale_shift_table"].logical_shape, (1, 6, 32)
        )

    def test_fused_bfl_qkv_splits_into_packed_rows(self):
        """FLUX.1 keeps q/k/v separate; GGUF packs whole rows, so rows split."""
        from sglang.multimodal_gen.configs.models.dits.flux import FluxConfig
        from sglang.multimodal_gen.runtime.loader.comfyui_checkpoints.spec import (
            effective_param_names_mapping,
            find_gguf_naming_spec,
        )
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
            gguf_runtime_weights,
        )

        arch = FluxConfig().arch_config
        arch.num_attention_heads, arch.attention_head_dim = 1, 32
        arch.guidance_embeds = True
        qkv = self.rand(96, 32)
        path = self._file(
            [_matrix_entry("double_blocks.0.img_attn.qkv.weight", qkv, self._Q8_0)]
        )
        names = read_gguf_tensor_meta(path).keys()
        self.assertIsNone(find_gguf_naming_spec("Flux2Transformer2DModel", names))
        spec = find_gguf_naming_spec("FluxTransformer2DModel", names)
        layout = build_gguf_runtime_layout(
            path,
            effective_param_names_mapping(spec, arch.param_names_mapping),
            convert=spec.gguf_convert_weights,
            convert_context=SimpleNamespace(arch_config=arch),
        )

        for index, name in enumerate(("to_q", "to_k", "to_v")):
            metadata = layout.tensor_meta[f"transformer_blocks.0.attn.{name}.weight"]
            self.assertEqual(metadata.logical_shape, (32, 32))
        selected = {"transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k"}
        loaded = dict(gguf_runtime_weights(layout, selected))
        packed = np.frombuffer(_quantized(qkv, self._Q8_0), dtype=np.uint8)
        packed = torch.from_numpy(packed.reshape(96, -1).copy())
        torch.testing.assert_close(
            loaded["transformer_blocks.0.attn.to_k.qweight"], packed[32:64]
        )
        # A layer the model builds without GGUF gets decoded rows instead.
        torch.testing.assert_close(
            loaded["transformer_blocks.0.attn.to_v.weight"].float(),
            _decoded(qkv, self._Q8_0)[64:].bfloat16().float(),
        )

    def test_sequential_wrapped_linear_is_found_by_its_parent_prefix(self):
        """Qwen-Image builds img_mod.1 with prefix img_mod."""
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
            gguf_runtime_weights,
        )

        path = self._file(
            [
                _matrix_entry(
                    "blocks.0.img_mod.1.weight", self.rand(64, 32), self._Q8_0
                ),
                _matrix_entry("blocks.0.ffn.0.weight", self.rand(32, 32), self._Q8_0),
                _matrix_entry("blocks.0.ffn.2.weight", self.rand(32, 32), self._Q8_0),
            ]
        )
        layout = build_gguf_runtime_layout(path, {})
        config = GGUFConfig("unused.gguf", layout.tensor_meta)
        layer = ReplicatedLinear(
            32, 64, bias=False, quant_config=config, prefix="blocks.0.img_mod"
        )
        self.assertIsInstance(layer.quant_method, GGUFLinearMethod)
        self.assertNotIn("blocks.0.ffn.weight", layout.tensor_meta)
        names = dict(gguf_runtime_weights(layout, config.selected))
        self.assertIn("blocks.0.img_mod.1.qweight", names)

    def test_model_name_prefix_is_ignored_in_lookup(self):
        """HunyuanVideo builds its layers under "Hunyuan."."""
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
        )

        path = self._file(
            [
                _matrix_entry(
                    "double_blocks.0.img_attn_qkv.weight", self.rand(96, 32), self._Q8_0
                )
            ]
        )
        config = GGUFConfig(
            "unused.gguf", build_gguf_runtime_layout(path, {}).tensor_meta
        )
        layer = ReplicatedLinear(
            32,
            96,
            bias=False,
            quant_config=config,
            prefix="Hunyuan.double_blocks.0.img_attn_qkv",
        )
        self.assertIsInstance(layer.quant_method, GGUFLinearMethod)
        self.assertIn("double_blocks.0.img_attn_qkv", config.selected)

    def test_converter_may_not_change_packed_row_width(self):
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
        )

        path = self._file([_matrix_entry("w.weight", self.rand(4, 64), self._Q8_0)])

        def transpose(weights, _):
            for name, tensor in weights:
                yield name, tensor.T

        with self.assertRaisesRegex(ValueError, "packed row width"):
            build_gguf_runtime_layout(path, {}, convert=transpose)

    def _mixed_ffn(self, w3_type):
        from sglang.multimodal_gen.configs.models.dits.zimage import ZImageDitConfig
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
        )

        w1, w3 = self.rand(64, 64), self.rand(64, 64)
        path = self._file(
            [
                _matrix_entry("layers.0.feed_forward.w1.weight", w1, self._Q8_0),
                _matrix_entry("layers.0.feed_forward.w3.weight", w3, w3_type),
            ]
        )
        mapping = ZImageDitConfig().arch_config.param_names_mapping
        return w1, w3, build_gguf_runtime_layout(path, mapping)

    @patch(
        "sglang.multimodal_gen.runtime.layers.quantization.gguf.dequantize_gguf_weight",
        side_effect=_cpu_dequantize,
    )
    def test_fused_shards_of_different_types_stay_packed(self, _):
        """Per-tensor quant mixes (e.g. Q5_K w1 with Q4_K w3) still fuse."""
        from sglang.multimodal_gen.runtime.layers.quantization.gguf import (
            GGUFMixedLinearMethod,
        )
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            gguf_runtime_weights,
        )

        w1, w3, layout = self._mixed_ffn(self._Q4_0)
        fused = layout.tensor_meta["layers.0.feed_forward.w13.weight"]
        self.assertEqual(
            [shard.weight_type for shard in fused.shards], [self._Q8_0, self._Q4_0]
        )
        config = GGUFConfig("unused.gguf", layout.tensor_meta)
        reference = torch.cat([_decoded(w1, self._Q8_0), _decoded(w3, self._Q4_0)])
        x = self.rand(3, 64)
        for tp_rank in (None, 0, 1):
            with self.subTest(tp_rank=tp_rank):
                group = (
                    SimpleNamespace(world_size=1, rank_in_group=0)
                    if tp_rank is None
                    else SimpleNamespace(world_size=2, rank_in_group=tp_rank)
                )
                layer = MergedColumnParallelLinear(
                    64,
                    [64, 64],
                    bias=False,
                    quant_config=config,
                    prefix="layers.0.feed_forward.w13",
                    tp_group=group,
                )
                self.assertIsInstance(layer.quant_method, GGUFMixedLinearMethod)
                ((name, flat),) = gguf_runtime_weights(layout, config.selected)
                self.assertEqual(name, "layers.0.feed_forward.w13.qweight")
                layer.qweight.weight_loader(layer.qweight, flat)
                rows = (
                    reference
                    if tp_rank is None
                    else torch.cat(
                        [
                            reference[32 * tp_rank : 32 * tp_rank + 32],
                            reference[64 + 32 * tp_rank : 64 + 32 * tp_rank + 32],
                        ]
                    )
                )
                output, _ = layer(x)
                torch.testing.assert_close(output, x @ rows.T)

    def test_shards_of_an_unquantized_fused_layer_load_one_by_one(self):
        """Packed with plain shards: the layer runs unquantized; the generic
        loader merges the decoded shards through the model's own mapping."""
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            gguf_runtime_weights,
        )

        w1, w3, layout = self._mixed_ffn(_F32)
        fused = layout.tensor_meta["layers.0.feed_forward.w13.weight"]
        self.assertFalse(fused.is_packed)
        loaded = dict(gguf_runtime_weights(layout, set()))
        torch.testing.assert_close(
            loaded["layers.0.feed_forward.w1.weight"].float(),
            _decoded(w1, self._Q8_0).bfloat16().float(),
        )
        torch.testing.assert_close(loaded["layers.0.feed_forward.w3.weight"], w3)

    def test_shards_stay_apart_when_the_model_keeps_separate_layers(self):
        """Qwen-Image builds add_q/k/v_proj separately once quantized."""
        from sglang.multimodal_gen.configs.models.dits.qwenimage import (
            QwenImageDitConfig,
        )
        from sglang.multimodal_gen.runtime.loader.gguf_weights import (
            build_gguf_runtime_layout,
            gguf_runtime_weights,
        )

        path = self._file(
            [
                _matrix_entry(
                    f"transformer_blocks.0.attn.add_{p}_proj.weight",
                    self.rand(32, 32),
                    self._Q8_0,
                )
                for p in "qkv"
            ]
        )
        layout = build_gguf_runtime_layout(
            path, QwenImageDitConfig().arch_config.param_names_mapping
        )
        selected = {f"transformer_blocks.0.attn.add_{p}_proj" for p in "qkv"}
        names = [name for name, _ in gguf_runtime_weights(layout, selected)]
        self.assertEqual(
            names, [f"transformer_blocks.0.attn.add_{p}_proj.qweight" for p in "qkv"]
        )


if __name__ == "__main__":
    unittest.main()
