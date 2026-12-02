"""CPU checks for the capture-side renorm kernel's bounded top-k contract."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.sampler import Sampler
from sglang.srt.sampling.sampling_params import TOP_K_ALL

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSamplingMaskKernelBounds(CustomTestCase):
    def test_mixed_top_k_capture_never_passes_the_unbounded_sentinel_to_renorm(self):
        """A finite-k peer must not send TOP_K_ALL to the capture renorm kernel."""
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        probs = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]])

        def top_k(values, ks):
            self.assertTrue(
                bool(((1 <= ks) & (ks <= values.shape[-1])).all()),
                "renorm received a top-k outside vocabulary bounds",
            )
            rows = []
            for row, k in zip(values, ks, strict=True):
                cutoff = row.topk(int(k)).values[-1]
                retained = row.masked_fill(row < cutoff, 0)
                rows.append(retained / retained.sum())
            return torch.stack(rows)

        def top_p(values, ps):
            sorted_values, order = values.sort(descending=True)
            keep = sorted_values.cumsum(-1) - sorted_values < ps[:, None]
            retained = sorted_values.masked_fill(~keep, 0)
            return torch.zeros_like(values).scatter(
                1, order, retained / retained.sum(-1, keepdim=True)
            )

        for min_p in (False, True):
            for capture_rows in ([0], [0, 1]):
                with self.subTest(min_p=min_p, capture_rows=capture_rows):
                    info = SimpleNamespace(
                        sampling_mask_batch_indices=torch.tensor(capture_rows),
                        sampling_seeds=None,
                        top_ks=torch.tensor([TOP_K_ALL, 2], dtype=torch.int32),
                        top_ps=torch.tensor([0.5, 0.8]),
                        min_ps=torch.tensor([0.0, 0.1 if min_p else 0.0]),
                        facts=SimpleNamespace(
                            need_top_k=True, need_top_p=True, need_min_p=min_p
                        ),
                    )
                    # The operator boundary is replaced with a checked CPU oracle;
                    # selection, capture-row routing and filtering remain production code.
                    with (
                        patch.object(
                            sampler_module,
                            "get_exec",
                            return_value=SimpleNamespace(
                                kernel=SimpleNamespace(sampling_backend="flashinfer")
                            ),
                        ),
                        patch.object(
                            sampler_module,
                            "top_k_renorm_prob",
                            side_effect=top_k,
                            create=True,
                        ),
                        patch.object(
                            sampler_module,
                            "top_p_renorm_prob",
                            side_effect=top_p,
                            create=True,
                        ),
                        patch.object(
                            sampler_module,
                            "top_k_top_p_sampling_from_probs",
                            side_effect=lambda values, *args, **kwargs: values.argmax(
                                -1
                            ),
                            create=True,
                        ),
                        patch.object(
                            sampler_module,
                            "min_p_sampling_from_probs",
                            side_effect=lambda values, *args, **kwargs: values.argmax(
                                -1
                            ),
                            create=True,
                        ),
                    ):
                        tokens, capture = sampler._sample_from_probs(
                            probs.clone(),
                            info,
                            torch.zeros(2, dtype=torch.int64),
                            False,
                        )
                    expected = torch.tensor(
                        [[True, True, False, False], [False, False, True, True]]
                    )[capture_rows]
                    self.assertTrue(torch.equal(capture.weights > 0, expected))
                    selected = tokens[capture_rows].long().view(-1, 1)
                    self.assertTrue(
                        torch.equal(
                            capture.selected_weight,
                            capture.weights.gather(1, selected).squeeze(1),
                        )
                    )
                    self.assertEqual(info.top_ks.tolist(), [TOP_K_ALL, 2])


if __name__ == "__main__":
    unittest.main()
