"""Dense Quark MXFP4 linears on GPUs without an FP4 GEMM (gfx942, gfx1250).

The loader dequantizes them to a float weight of twice the width and drops the block
scales. These tests cover what that changed layout must not break: per-GPU selection in a
mixed node, activation dtypes, presharded caches, online updates and remote receivers.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.quantization.quark.quark import QuarkLinearMethod
from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
    QuarkW4A4MXFP4,
    _dequant_mxfp4_to_bf16,
    _dequantizes_linear,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_loader import loader as loader_module
from sglang.srt.model_loader.loader import (
    PreshardedModelLoader,
    RemoteInstanceModelLoader,
)
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
    compute_nccl_param_names_digest,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import is_hip
from sglang.srt.utils.device import (
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

ROWS, COLS = 64, 256


def _packed_weights() -> dict:
    g = torch.Generator().manual_seed(0)
    return {
        "proj.weight": torch.randint(
            0, 256, (ROWS, COLS // 2), dtype=torch.uint8, generator=g
        ),
        # E8M0 scales near the bias of 127 keep the values finite in fp16 too.
        "proj.weight_scale": torch.randint(
            118, 124, (ROWS, COLS // 32), dtype=torch.uint8, generator=g
        ),
    }


class _Model(torch.nn.Module):
    """One dense Quark MXFP4 linear, created as QuarkConfig creates it."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Module()
        self.proj.scheme = QuarkW4A4MXFP4({}, {})
        self.proj.quant_method = QuarkLinearMethod(SimpleNamespace())
        self.proj.quant_method.create_weights(
            self.proj,
            input_size_per_partition=COLS,
            output_partition_sizes=[ROWS],
            input_size=COLS,
            output_size=ROWS,
            params_dtype=torch.get_default_dtype(),
            weight_loader=lambda param, loaded: param.data.copy_(loaded),
        )

    def load_weights(self, weights):
        for name, tensor in weights:
            self.get_parameter(name).data.copy_(tensor)

    def forward(self, x, bias=None):
        return self.proj.quant_method.apply(self.proj, x, bias)


def _gate(dequantize: bool):
    return mock.patch.object(
        quark_w4a4_mxfp4, "_dequantizes_linear", return_value=dequantize
    )


def _loaded_model(dtype=torch.bfloat16) -> _Model:
    with set_default_torch_dtype(dtype), _gate(True):
        model = _Model()
        model.load_weights(_packed_weights().items())
        model.proj.quant_method.process_weights_after_loading(model.proj)
    return model


def _expected_weight(dtype=torch.bfloat16) -> torch.Tensor:
    packed = _packed_weights()
    return _dequant_mxfp4_to_bf16(
        packed["proj.weight"], packed["proj.weight_scale"]
    ).to(dtype)


class TestActivationDtype(CustomTestCase):
    def test_output_matches_a_plain_linear_for_either_activation_dtype(self):
        for dtype in (torch.bfloat16, torch.float16):
            model, weight = _loaded_model(dtype), _expected_weight(dtype)
            self.assertIsNone(model.proj.weight_scale)
            torch.testing.assert_close(model.proj.weight.data, weight, rtol=0, atol=0)
            bias = torch.ones(ROWS, dtype=dtype)
            for x_dtype in (torch.bfloat16, torch.float16):
                with self.subTest(model=dtype, activation=x_dtype):
                    x = torch.randn(3, COLS).to(x_dtype)
                    torch.testing.assert_close(
                        model(x, bias),
                        torch.nn.functional.linear(x.to(dtype), weight, bias),
                    )

    @unittest.skipUnless(is_hip() and is_gfx942_supported(), "needs a gfx942 GPU")
    def test_fp16_model_takes_deepseek_absorbed_v(self):
        """The absorbed V of an unquantized kv_b_proj is bf16 in an fp16 model."""
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm,
        )

        heads, latent = 4, 32
        model = _loaded_model(torch.float16).cuda()
        attn = SimpleNamespace(
            num_local_heads=heads,
            w_kc=torch.empty(0, dtype=torch.float16, device="cuda"),
            w_vc=torch.randn(
                heads, latent, COLS // heads, dtype=torch.float16, device="cuda"
            ),
            w_vc_bf16=None,
            w_scale=1.0,
            o_proj=model.proj,
        )
        latent_out = torch.randn(3, heads, latent, dtype=torch.float16, device="cuda")
        with get_context().override_server_args(model_path="dummy"):
            absorbed = forward_mla_rocm.rocm_absorb_v_bmm(attn, latent_out)
        self.assertEqual(absorbed.dtype, torch.bfloat16)
        out = model(absorbed)
        self.assertEqual(out.dtype, torch.float16)
        torch.testing.assert_close(
            out,
            torch.nn.functional.linear(
                absorbed.half(), _expected_weight(torch.float16).cuda()
            ),
        )


class TestWorkerGpuSelection(CustomTestCase):
    def test_mixed_nodes_follow_the_workers_gpu(self):
        """The worker runs on GPU 1; GPU 0 has the other architecture."""
        probes = (is_gfx95_supported, is_gfx942_supported, is_gfx1250_supported)
        for archs in (("gfx950", "gfx942"), ("gfx942", "gfx950")):
            for probe in probes:
                probe.cache_clear()
                self.addCleanup(probe.cache_clear)
            with (
                self.subTest(archs=archs),
                mock.patch("sglang.srt.utils.device.is_hip", return_value=True),
                mock.patch.object(quark_w4a4_mxfp4, "_is_hip", True),
                mock.patch.object(torch.cuda, "current_device", return_value=1),
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    side_effect=lambda i: SimpleNamespace(gcnArchName=archs[i]),
                ),
            ):
                for index in (0, 1):
                    self.assertEqual(
                        _dequantizes_linear(torch.device("cuda", index)),
                        archs[index] == "gfx942",
                    )
                # A CPU-offloaded or meta weight belongs to the worker's GPU.
                for device in ("cuda", "cpu", "meta"):
                    self.assertEqual(
                        _dequantizes_linear(torch.device(device)),
                        archs[1] == "gfx942",
                    )


class TestPreshardedCache(CustomTestCase):
    def _load(self, root: str, dequantize: bool):
        """Load through PreshardedModelLoader; return the model, its cache folder and
        whether the checkpoint was read."""
        config = SimpleNamespace(
            quantization="quark",
            dtype=torch.bfloat16,
            model_path=root,
            is_draft_model=False,
        )
        loader = PreshardedModelLoader(
            LoadConfig(model_loader_extra_config={"presharded_path": root})
        )
        checkpoint = mock.Mock(
            side_effect=lambda *_: iter(list(_packed_weights().items()))
        )
        with (
            _gate(dequantize),
            get_context().override_server_args(model_path="dummy"),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_moe_cp_size", return_value=1
            ),
            mock.patch.object(
                loader_module, "_get_quantization_config", return_value=None
            ),
            mock.patch.object(
                loader_module, "_initialize_model", side_effect=lambda *_: _Model()
            ),
            mock.patch.object(loader, "_get_all_weights", checkpoint),
        ):
            folder = loader._presharded_dir(config)
            model = loader.load_model(
                model_config=config, device_config=SimpleNamespace(device="cpu")
            )
        return model, folder, checkpoint.called

    def test_caches_of_the_two_layouts_never_mix(self):
        with tempfile.TemporaryDirectory() as root:
            packed, packed_dir, _ = self._load(root, dequantize=False)
            self.assertEqual(packed.proj.weight.dtype, torch.uint8)

            # The packed cache is a miss: read the checkpoint again and dump anew.
            first, folder, read_checkpoint = self._load(root, dequantize=True)
            self.assertNotEqual(folder, packed_dir)
            self.assertTrue(read_checkpoint)
            # Expanded to expanded is a hit.
            again, _, read_checkpoint = self._load(root, dequantize=True)
            self.assertFalse(read_checkpoint)
            x = torch.randn(3, COLS, dtype=torch.bfloat16)
            for model in (first, again):
                torch.testing.assert_close(
                    model.proj.weight.data, _expected_weight(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    model(x), torch.nn.functional.linear(x, _expected_weight())
                )

            # Even if the key matched, packed tensors must not be copied.
            os.rename(folder, folder + ".new")
            os.rename(packed_dir, folder)
            with (
                mock.patch.object(
                    PreshardedModelLoader, "_shard_config_matches", return_value=True
                ),
                self.assertRaisesRegex(ValueError, "another weight layout"),
            ):
                self._load(root, dequantize=True)


class TestOnlineUpdate(CustomTestCase):
    def test_disk_update_is_refused_before_any_write(self):
        model = _loaded_model()
        x = torch.randn(3, COLS, dtype=torch.bfloat16)
        before, weight = model(x), model.proj.weight
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=SimpleNamespace(model_path="old"),
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=mock.Mock(side_effect=AssertionError("updated")),
            recapture_cuda_graph=mock.Mock(),
            get_model_runner=mock.Mock(),
        )
        with get_context().override_server_args(model_path="dummy"):
            # The second try stands for a client going back to the old checkpoint.
            for path in ("new", "old"):
                ok, message = updater.update_weights_from_disk(path, "auto")
                self.assertFalse(ok)
                self.assertIn("dense Quark MXFP4 linears", message)
            rejection = updater.load_rejection("begin_weight_update")
        self.assertIn("dense Quark MXFP4 linears", rejection)
        self.assertIs(model.proj.weight, weight)
        self.assertIsNone(getattr(model, "_weights_invalid_error", None))
        torch.testing.assert_close(model(x), before, rtol=0, atol=0)


class TestRemoteReceiver(CustomTestCase):
    def test_receiver_manifest_and_output_match_the_seed(self):
        def manifest(model):
            # What the TransferEngine check compares, by name.
            return {
                name: (p.numel(), p.element_size())
                for name, p in model.named_parameters()
            }

        seed = _loaded_model()
        x = torch.randn(3, COLS, dtype=torch.bfloat16)

        def transfer(model, *_):
            self.assertEqual(
                compute_nccl_param_names_digest(model),
                compute_nccl_param_names_digest(seed),
            )
            self.assertEqual(manifest(model), manifest(seed))
            for target, source in zip(model.parameters(), seed.parameters()):
                target.data.copy_(source.data)
            return True

        for backend, method in (
            (
                RemoteInstanceWeightLoaderBackend.NCCL,
                "load_model_from_remote_instance_by_nccl",
            ),
            (
                RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE,
                "load_model_from_remote_instance_by_transfer_engine",
            ),
        ):
            loader = RemoteInstanceModelLoader(
                LoadConfig(
                    load_format="remote_instance",
                    remote_instance_weight_loader_backend=backend,
                    remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                    remote_instance_weight_loader_seed_instance_service_port=1,
                    remote_instance_weight_loader_send_weights_group_ports=[2],
                    remote_instance_weight_loader_transfer_engine=mock.Mock(),
                    tp_rank=0,
                )
            )
            with (
                self.subTest(backend=backend),
                _gate(True),
                mock.patch.object(
                    loader_module, "_get_quantization_config", return_value=None
                ),
                mock.patch.object(
                    loader_module, "_initialize_model", side_effect=lambda *_: _Model()
                ),
                mock.patch.object(loader_module, "create_remote_connector"),
                mock.patch.object(
                    loader_module,
                    "get_connector_type",
                    return_value=loader_module.ConnectorType.INSTANCE,
                ),
                mock.patch.object(loader_module, "register_memory_region"),
                mock.patch.object(loader, method, side_effect=transfer),
            ):
                receiver = loader.load_model(
                    model_config=SimpleNamespace(
                        dtype=torch.bfloat16, quantization="quark"
                    ),
                    device_config=SimpleNamespace(device="cpu"),
                )
            torch.testing.assert_close(receiver(x), seed(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
