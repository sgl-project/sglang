"""CPU tests for reloading MXFP4 MoE weights on the aiter path.

A reload (update_weights_from_disk) loads checkpoint values into the same
parameters and runs process_weights_after_loading again, with the CUDA graphs
captured at startup still reading the parameters' storage. So post-processing must
keep each parameter object (its weight_loader) and its storage, and the restore
step must hand the loader the create_weights shapes and values again.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization import mxfp4
from sglang.test.test_utils import CustomTestCase

E, N, K = 2, 64, 64
_LOADER = object()


def _param(t):
    p = torch.nn.Parameter(t, requires_grad=False)
    p.weight_loader = object()
    return p


class TestMxfp4AiterReload(CustomTestCase):
    def test_write_in_place_keeps_parameter_and_storage(self):
        param = _param(torch.zeros(E, N, K // 32, dtype=torch.uint8))
        loader, ptr = param.weight_loader, param.data_ptr()
        shuffled = torch.arange(E * N * K // 32, dtype=torch.uint8).view(E * N, -1)
        mxfp4._write_in_place(param, shuffled)
        self.assertIs(param.weight_loader, loader)
        self.assertEqual(param.data_ptr(), ptr)
        self.assertEqual(tuple(param.shape), (E * N, K // 32))
        self.assertTrue(torch.equal(param.data, shuffled))
        with self.assertRaises(AssertionError):
            mxfp4._write_in_place(param, shuffled.to(torch.int32))

    def test_padded_scale_keeps_its_storage_across_reloads(self):
        """aiter's scale shuffles pad (rows to 256, columns to 8), so the first load
        needs new storage; the restore and every later write must reuse it."""
        # E * K = 128 rows of 12 scales (a 384-wide expert) pad to 256 x 16.
        create_shape = torch.Size((E, K, 12))
        param = _param(torch.zeros(create_shape, dtype=torch.uint8))
        loader = param.weight_loader
        padded = (torch.arange(256 * 16) % 251).to(torch.uint8).view(256, 16)
        mxfp4._write_in_place(param, padded.clone())
        self.assertIs(param.weight_loader, loader)
        self.assertTrue(torch.equal(param.data, padded))
        ptr = param.data_ptr()

        layer = SimpleNamespace(
            w13_weight=_param(torch.zeros(1, dtype=torch.uint8)),
            w2_weight=_param(torch.zeros(1, dtype=torch.uint8)),
            w13_weight_scale=param,
            w2_weight_scale=_param(torch.zeros(1, dtype=torch.uint8)),
            aiter_mxfp4_scale_shapes=(create_shape, torch.Size((1,))),
        )
        mxfp4._restore_aiter_moe_weights(layer, with_bias=False)
        self.assertEqual(param.shape, create_shape)
        self.assertEqual(param.data_ptr(), ptr)
        self.assertTrue(bool((param.data == mxfp4._UE8M0_ONE).all()))

        mxfp4._write_in_place(param, padded.flip(0))
        self.assertEqual(param.data_ptr(), ptr)
        self.assertTrue(torch.equal(param.data, padded.flip(0)))

    def test_restore_gives_back_create_weights_shapes_and_values(self):
        """The loader writes only the unpadded part, so values the shuffle moved
        into the padding must not survive into the next post-processing."""
        layer = SimpleNamespace(
            w13_weight=_param(torch.randint(0, 255, (E, N, K // 2), dtype=torch.uint8)),
            w2_weight=_param(torch.randint(0, 255, (E, K, N // 2), dtype=torch.uint8)),
            w13_weight_bias=_param(torch.randn(E, N)),
            w2_weight_bias=_param(torch.randn(E, K)),
            w13_weight_scale=_param(
                torch.randint(0, 255, (E * N, K // 32), dtype=torch.uint8)
            ),
            w2_weight_scale=_param(
                torch.randint(0, 255, (E * K, N // 32), dtype=torch.uint8)
            ),
            aiter_mxfp4_scale_shapes=(
                torch.Size((E, N, K // 32)),
                torch.Size((E, K, N // 32)),
            ),
        )
        ptrs = {
            n: getattr(layer, n).data_ptr() for n in vars(layer) if n.startswith("w")
        }
        mxfp4._restore_aiter_moe_weights(layer, with_bias=True)

        self.assertEqual(tuple(layer.w13_weight_scale.shape), (E, N, K // 32))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (E, K, N // 32))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            self.assertTrue(bool((getattr(layer, name).data == mxfp4._UE8M0_ONE).all()))
        for name in ("w13_weight", "w2_weight", "w13_weight_bias", "w2_weight_bias"):
            self.assertTrue(bool((getattr(layer, name).data == 0).all()))
        for name, ptr in ptrs.items():
            self.assertEqual(getattr(layer, name).data_ptr(), ptr, name)

    def test_non_gated_shuffle_keeps_parameters_and_records_scale_shapes(self):
        """The non-gated (ReLU²) aiter path shuffles in place like the gated one,
        so a reload finds the same parameters and storage and can restore the
        scales."""
        layer = SimpleNamespace(
            w13_weight=_param(torch.randint(0, 255, (E, N, K // 2), dtype=torch.uint8)),
            w2_weight=_param(torch.randint(0, 255, (E, K, N // 2), dtype=torch.uint8)),
            w13_weight_scale=_param(torch.ones(E, N, K // 32, dtype=torch.uint8)),
            w2_weight_scale=_param(torch.ones(E, K, N // 32, dtype=torch.uint8)),
        )
        params = {n: getattr(layer, n) for n in vars(layer)}
        loaders = {n: p.weight_loader for n, p in params.items()}
        storage = {n: p.data_ptr() for n, p in params.items()}
        with (
            mock.patch.object(
                mxfp4,
                "shuffle_weight_a16w4",
                lambda w, *a: w.data.flip(-1),
                create=True,
            ),
            mock.patch.object(
                mxfp4, "shuffle_scale_a16w4", lambda s, *a: s.flip(0), create=True
            ),
        ):
            mxfp4.Mxfp4MoEMethod._shuffle_aiter_non_gated_weights(layer)
        for name, param in params.items():
            self.assertIs(getattr(layer, name), param, name)
            self.assertIs(param.weight_loader, loaders[name], name)
            # CUDA graphs captured before a reload read this storage
            self.assertEqual(param.data_ptr(), storage[name], name)
        self.assertEqual(
            layer.aiter_mxfp4_scale_shapes,
            (torch.Size((E, N, K // 32)), torch.Size((E, K, N // 32))),
        )

    def _gated_aiter_layer(self, stack: ExitStack):
        """The gated aiter path (gpt-oss) through the real constructor and
        create_weights, with the backend getters and aiter's shuffles patched."""
        runner = SimpleNamespace(
            is_flashinfer_mxfp4=lambda: False,
            is_flashinfer_prims_ts=lambda: False,
            is_hpc_ops=lambda: False,
            is_marlin=lambda: False,
            is_auto=lambda: False,
            is_aiter=lambda: True,
            is_deep_gemm=lambda: False,
        )
        a2a = SimpleNamespace(is_megamoe=lambda: False, is_mori=lambda: False)
        exec_args = SimpleNamespace(
            moe=SimpleNamespace(flashinfer_mxfp4_moe_precision="default")
        )
        flip_weight = lambda w, *a, **k: w.data.flip(-1)
        flip_scale = lambda s, *a, **k: s.flip(0)
        for name, value in (
            ("get_moe_runner_backend", lambda: runner),
            ("get_moe_a2a_backend", lambda: a2a),
            ("get_exec", lambda: exec_args),
            ("shuffle_weight", flip_weight),
            ("shuffle_scale", flip_scale),
            ("shuffle_weight_a16w4", flip_weight),
            ("shuffle_scale_a16w4", flip_scale),
        ):
            stack.enter_context(mock.patch.object(mxfp4, name, value, create=True))
        method = mxfp4.Mxfp4MoEMethod(prefix="model.layers.0.mlp.experts")
        self.assertTrue(method.use_aiter_moe)
        layer = torch.nn.Module()
        layer.num_local_experts = E
        layer.hidden_size = 256
        layer.intermediate_size_per_partition = 256
        layer.moe_runner_config = SimpleNamespace(
            is_gated=True, gate_up_interleaved=True, activation="swiglu"
        )
        method.create_weights(
            layer,
            num_experts=E,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.bfloat16,
            with_bias=True,
            weight_loader=_LOADER,
        )
        return method, layer

    @staticmethod
    def _load_experts(layer, experts):
        """What the checkpoint loader writes: nonzero weights for these experts."""
        for name in ("w13_weight", "w2_weight"):
            param = getattr(layer, name)
            for e in experts:
                param.data[e].random_(1, 255)

    def test_gated_reload_keeps_parameters_and_storage(self):
        """Post-processing, the restore before a reload and post-processing again
        keep every parameter object, its weight loader and its storage."""
        with ExitStack() as stack:
            method, layer = self._gated_aiter_layer(stack)
            create_shapes = (
                layer.w13_weight_scale.shape,
                layer.w2_weight_scale.shape,
            )
            params = dict(layer.named_parameters())
            self.assertEqual(len(params), 6)

            # The first post-processing may move storage (the scale padding, the
            # fp32 biases); the CUDA graphs are captured after it.
            self._load_experts(layer, range(E))
            method.process_weights_after_loading(layer)
            for name, param in params.items():
                self.assertIs(getattr(layer, name), param, name)
                self.assertIs(param.weight_loader, _LOADER, name)
            ptrs = {n: p.data_ptr() for n, p in params.items()}
            self.assertEqual(layer.aiter_mxfp4_scale_shapes, create_shapes)

            method.restore_weights_before_loading(layer)
            self.assertEqual(
                (layer.w13_weight_scale.shape, layer.w2_weight_scale.shape),
                create_shapes,
            )
            self._load_experts(layer, range(E))
            method.process_weights_after_loading(layer)
            for name, param in params.items():
                self.assertIs(getattr(layer, name), param, name)
                self.assertIs(param.weight_loader, _LOADER, name)
                self.assertEqual(param.data_ptr(), ptrs[name], name)

    def test_partial_reload_fails_instead_of_serving_zeroed_experts(self):
        """The restore zeroes every expert, so an update that sends only some of
        them (a weight_name_filter, a partial session) must fail, not serve zeros."""
        with ExitStack() as stack:
            method, layer = self._gated_aiter_layer(stack)
            self._load_experts(layer, range(E))
            method.process_weights_after_loading(layer)
            method.restore_weights_before_loading(layer)
            self._load_experts(layer, [0])
            with self.assertRaisesRegex(RuntimeError, r"1 of 2 local experts"):
                method.process_weights_after_loading(layer)


if __name__ == "__main__":
    unittest.main()
