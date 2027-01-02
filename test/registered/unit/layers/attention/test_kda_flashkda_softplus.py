import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.kernels import kda_flashkda
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _descriptor(shape, dtype=torch.bfloat16, ndim=None):
    return SimpleNamespace(
        shape=shape,
        dtype=dtype,
        ndim=len(shape) if ndim is None else ndim,
        is_cuda=True,
        device="cuda",
    )


def _softplus_descriptors(length=128):
    q = _descriptor((1, length, 16, 128))
    return dict(
        q=q,
        k=_descriptor(q.shape),
        v=_descriptor(q.shape),
        g=_descriptor(q.shape),
        beta=_descriptor(q.shape[:-1]),
        ssm_states=_descriptor((4, 16, 128, 128), torch.float32),
        cache_indices=SimpleNamespace(numel=lambda: 1),
        query_start_loc=SimpleNamespace(numel=lambda: 2),
        A_log=SimpleNamespace(numel=lambda: 16),
        dt_bias=SimpleNamespace(numel=lambda: 16 * 128),
        beta_is_raw=True,
    )


def _adapter_inputs(length=128):
    q = torch.randn(1, length, 16, 128, dtype=torch.bfloat16)
    storage = torch.randn(5, 16, 128, 256, dtype=torch.float32)
    pool = storage[..., ::2]
    return dict(
        q=q,
        k=torch.randn_like(q),
        v=torch.randn_like(q),
        g=torch.randn_like(q),
        beta=torch.randn(1, length, 16, dtype=torch.bfloat16),
        ssm_states=pool,
        cache_indices=torch.tensor([3], dtype=torch.int64),
        query_start_loc=torch.tensor([0, length], dtype=torch.int64),
        A_log=torch.randn(1, 1, 16, 1, dtype=torch.float32),
        dt_bias=torch.randn(16 * 128, dtype=torch.float32),
        lower_bound=None,
        beta_is_raw=True,
    )


class TestFlashKDASoftplusCPU(CustomTestCase):
    def test_softplus_semantic_eligibility(self):
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            self.assertTrue(
                kda_flashkda.FlashKDAKernel._softplus_eligible(
                    **_softplus_descriptors()
                )
            )
            self.assertFalse(
                kda_flashkda.FlashKDAKernel._softplus_eligible(
                    **_softplus_descriptors(length=255)
                )
            )
            cases = {
                "sm100": ("capability", (10, 0)),
                "heads": ("q", _descriptor((1, 128, 8, 128))),
                "dimension": ("q", _descriptor((1, 128, 16, 64))),
                "batch": ("query_start_loc", SimpleNamespace(numel=lambda: 3)),
                "post_sigmoid_beta": ("beta_is_raw", False),
                "fp32_input": ("q", _descriptor((1, 128, 16, 128), torch.float32)),
                "bf16_state": (
                    "ssm_states",
                    _descriptor((4, 16, 128, 128), torch.bfloat16),
                ),
            }
            for name, (key, value) in cases.items():
                with self.subTest(name=name):
                    inputs = _softplus_descriptors()
                    if key != "capability":
                        inputs[key] = value
                    capability = value if key == "capability" else (9, 0)
                    with patch.object(
                        torch.cuda, "get_device_capability", return_value=capability
                    ):
                        self.assertFalse(
                            kda_flashkda.FlashKDAKernel._softplus_eligible(**inputs)
                        )

    def test_softplus_route_and_graph_forwarding(self):
        inputs = [torch.empty(0)] * 5
        kwargs = dict(
            ssm_states=torch.ones(1, 1, 128, 128),
            cache_indices=torch.tensor([0]),
            query_start_loc=torch.tensor([0, 128]),
            lower_bound=None,
            extend_seq_lens_cpu=[128],
            beta_is_raw=True,
        )
        output = torch.zeros(1, 128, 1, 128)
        chunk_indices = torch.tensor([[0, 0]], dtype=torch.int32)
        chunk_offsets = torch.tensor([0], dtype=torch.int32)
        cases = [
            ("fused_64", {"extend_seq_lens_cpu": [64]}, False),
            ("fused_2048", {"extend_seq_lens_cpu": [2048]}, False),
            ("fused_4096", {"extend_seq_lens_cpu": [4096]}, False),
            ("fused_8192", {"extend_seq_lens_cpu": [8192]}, False),
            ("short_63", {"extend_seq_lens_cpu": [63]}, True),
            ("long_8193", {"extend_seq_lens_cpu": [8193]}, True),
            ("missing_cpu_lengths", {"extend_seq_lens_cpu": None}, True),
            ("speculative", {"is_spec_decode": True}, True),
            ("tracked", {"return_intermediate_states": True}, True),
        ]
        for name, overrides, fallback in cases:
            with self.subTest(name=name):
                with (
                    patch.object(
                        kda_flashkda.FlashKDAKernel,
                        "_softplus_eligible",
                        return_value=True,
                    ),
                    patch.object(
                        kda_flashkda.FlashKDAKernel,
                        "_flashkda_extend",
                        return_value=output,
                    ) as fused,
                    patch.object(
                        kda_flashkda,
                        "_triton_fallback",
                        return_value=(output, None)
                        if overrides.get("return_intermediate_states")
                        else output,
                    ) as triton,
                    patch.object(torch, "aminmax", side_effect=AssertionError),
                ):
                    result = kda_flashkda.FlashKDAKernel().extend(
                        *inputs,
                        **(kwargs | overrides),
                        chunk_indices=chunk_indices,
                        chunk_offsets=chunk_offsets,
                    )
                if fallback:
                    fused.assert_not_called()
                    triton.assert_called_once()
                    self.assertIs(
                        triton.call_args.kwargs["chunk_indices"], chunk_indices
                    )
                    self.assertIs(
                        triton.call_args.kwargs["chunk_offsets"], chunk_offsets
                    )
                else:
                    fused.assert_called_once()
                    triton.assert_not_called()
                    self.assertIs(result, output)

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(kda_flashkda.FlashKDAKernel, "_softplus_eligible") as eligible,
            patch.object(
                kda_flashkda, "_triton_fallback", return_value=output
            ) as triton,
            patch.object(kda_flashkda.FlashKDAKernel, "_flashkda_extend") as fused,
        ):
            result = kda_flashkda.FlashKDAKernel().extend(
                *inputs,
                **kwargs,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )
        self.assertIs(result, output)
        eligible.assert_not_called()
        fused.assert_not_called()
        triton.assert_called_once()
        self.assertIs(triton.call_args.kwargs["chunk_indices"], chunk_indices)
        self.assertIs(triton.call_args.kwargs["chunk_offsets"], chunk_offsets)

    def test_bounded_length_policy_unchanged(self):
        for length, expected in ((63, True), (64, False), (2048, False), (2049, True)):
            with self.subTest(length=length):
                self.assertEqual(
                    kda_flashkda.FlashKDAKernel._should_fall_back(
                        lower_bound=-5.0,
                        is_spec_decode=False,
                        query_start_loc=torch.tensor([0, length]),
                        extend_seq_lens_cpu=[length],
                    ),
                    expected,
                )

    def test_capture_check_without_cuda_driver(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                side_effect=AssertionError("capture query must not run without CUDA"),
            ),
        ):
            self.assertFalse(
                kda_flashkda.FlashKDAKernel._should_fall_back(
                    lower_bound=-5.0,
                    is_spec_decode=False,
                    query_start_loc=torch.tensor([0, 128]),
                    extend_seq_lens_cpu=[128],
                )
            )

    def test_softplus_schema_detection(self):
        schemas = (
            (
                "flash_kda::fwd(Tensor q, float? lower_bound, Tensor cu_seqlens) -> ()",
                True,
            ),
            (
                "flash_kda::fwd(Tensor q, float lower_bound, Tensor cu_seqlens) -> ()",
                False,
            ),
        )
        for schema, expected in schemas:
            with self.subTest(schema=schema):
                ops = SimpleNamespace(
                    flash_kda=SimpleNamespace(
                        fwd=SimpleNamespace(default=SimpleNamespace(_schema=schema))
                    )
                )
                with patch.object(kda_flashkda.torch, "ops", ops):
                    self.assertEqual(kda_flashkda._supports_softplus_schema(), expected)

    def test_softplus_legacy_abi_falls_back_on_first_eligible_request(self):
        inputs = _adapter_inputs() | {"extend_seq_lens_cpu": [128]}
        original = inputs["ssm_states"].clone()
        output = torch.empty_like(inputs["v"])

        with (
            patch.object(
                kda_flashkda.FlashKDAKernel,
                "_softplus_eligible",
                return_value=True,
            ),
            patch.object(kda_flashkda, "_load_flash_kda") as load,
            patch.object(kda_flashkda, "_supports_softplus_schema", return_value=False),
            patch.object(
                kda_flashkda, "_triton_fallback", return_value=output
            ) as triton,
        ):
            result = kda_flashkda.FlashKDAKernel().extend(**inputs)

        self.assertIs(result, output)
        load.assert_called_once()
        load.return_value.fwd.assert_not_called()
        triton.assert_called_once()
        self.assertIsNone(triton.call_args.kwargs["lower_bound"])
        self.assertTrue(triton.call_args.kwargs["beta_is_raw"])
        torch.testing.assert_close(inputs["ssm_states"], original, atol=0, rtol=0)

    def test_softplus_missing_dependency_falls_back(self):
        inputs = _adapter_inputs() | {"extend_seq_lens_cpu": [128]}
        output = torch.empty_like(inputs["v"])

        with (
            patch.object(
                kda_flashkda.FlashKDAKernel,
                "_softplus_eligible",
                return_value=True,
            ),
            patch.object(
                kda_flashkda,
                "_load_flash_kda",
                side_effect=ImportError("flash_kda is not installed"),
            ) as load,
            patch.object(kda_flashkda, "_supports_softplus_schema") as schema,
            patch.object(
                kda_flashkda, "_triton_fallback", return_value=output
            ) as triton,
        ):
            result = kda_flashkda.FlashKDAKernel().extend(**inputs)

        self.assertIs(result, output)
        load.assert_called_once()
        schema.assert_not_called()
        triton.assert_called_once()

    def test_softplus_adapter_raw_beta_int32_and_state_scatter(self):
        inputs = _adapter_inputs()
        inputs["query_start_loc_i64"] = inputs["query_start_loc"] + 100
        original = inputs["ssm_states"].clone()
        calls = []

        def fake_fwd(*args, **kwargs):
            calls.append((args, kwargs))
            args[6].fill_(0.25)
            kwargs["final_state"].copy_(kwargs["initial_state"] + 1.0)

        with (
            patch.object(
                kda_flashkda,
                "_load_flash_kda",
                return_value=SimpleNamespace(fwd=fake_fwd),
            ),
            patch.object(kda_flashkda, "_supports_softplus_schema", return_value=True),
        ):
            out = kda_flashkda.FlashKDAKernel()._flashkda_extend(**inputs)

        self.assertEqual(out.shape, inputs["v"].shape)
        self.assertEqual(len(calls), 1)
        args, call_kwargs = calls[0]
        self.assertIsNone(args[9])
        self.assertEqual(args[4].dtype, torch.bfloat16)
        torch.testing.assert_close(args[4], inputs["beta"], atol=0, rtol=0)
        self.assertEqual(call_kwargs["cu_seqlens"].dtype, torch.int32)
        torch.testing.assert_close(
            call_kwargs["cu_seqlens"], inputs["query_start_loc"].to(torch.int32)
        )
        self.assertEqual(args[7].shape, (16,))
        self.assertEqual(args[8].shape, (16, 128))
        self.assertEqual(args[7].dtype, torch.float32)
        self.assertEqual(args[8].dtype, torch.float32)
        torch.testing.assert_close(
            inputs["ssm_states"][3], original[3] + 1.0, atol=0, rtol=0
        )
        untouched = torch.tensor([0, 1, 2, 4])
        torch.testing.assert_close(
            inputs["ssm_states"][untouched],
            original[untouched],
            atol=0,
            rtol=0,
        )

    def test_legacy_bounded_adapter_uses_precomputed_int64(self):
        inputs = _adapter_inputs()
        inputs["lower_bound"] = -5.0
        inputs["query_start_loc_i64"] = inputs["query_start_loc"].to(torch.int64)
        calls = []

        def fake_fwd(*args, **kwargs):
            calls.append((args, kwargs))

        with (
            patch.object(
                kda_flashkda,
                "_load_flash_kda",
                return_value=SimpleNamespace(fwd=fake_fwd),
            ),
            patch.object(kda_flashkda, "_supports_softplus_schema", return_value=False),
        ):
            kda_flashkda.FlashKDAKernel()._flashkda_extend(**inputs)
        self.assertEqual(calls[0][1]["cu_seqlens"].dtype, torch.int64)
        self.assertIs(calls[0][1]["cu_seqlens"], inputs["query_start_loc_i64"])


if __name__ == "__main__":
    unittest.main()
