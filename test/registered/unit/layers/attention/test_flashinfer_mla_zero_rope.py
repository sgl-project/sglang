import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestFlashInferMLAZeroRope(CustomTestCase):
    def test_paged_query_shapes(self):
        backend = mla.FlashInferMLAAttnBackend.__new__(mla.FlashInferMLAAttnBackend)
        backend.token_to_kv_pool = Mock()
        batch = SimpleNamespace(attn_attend_prefix_cache=None, attn_dcp_metadata=None)
        heads, width = 8, 128
        for tokens, rope in [(4, 0), (0, 0), (4, 64)]:
            q = torch.randn(tokens, heads, width)
            pe = torch.randn(tokens, heads, rope)
            layer = SimpleNamespace(
                layer_id=0,
                logit_cap=0,
                tp_q_head_num=heads,
                head_dim=width + rope,
                v_head_dim=width,
            )
            backend.kv_layers.read.return_value.key.return_value = torch.randn(
                4, 1, width + rope
            )

            def run(q_nope, q_rope, ckv, kpe, **kwargs):
                torch.testing.assert_close(q_nope, q)
                torch.testing.assert_close(q_rope, pe)
                self.assertEqual(kpe.shape[-1], rope)
                return kwargs["out"].copy_(q_nope)

            wrapper = SimpleNamespace(run=run)
            for mode in [ForwardMode.EXTEND, ForwardMode.DECODE]:
                batch.forward_mode = mode
                if mode.is_decode():
                    backend.forward_metadata = mla.DecodeMetadata(wrapper)
                    forward = backend.forward_decode
                else:
                    backend.forward_metadata = mla.PrefillMetadata(wrapper, False)
                    forward = backend.forward_extend
                with get_parallel().override(dcp_enabled=False):
                    for query, pos in [
                        (q, pe.flatten(1)),
                        (q, pe),
                        (torch.cat([q, pe], dim=-1), None),
                    ]:
                        out = forward(query, None, None, layer, batch, q_rope=pos)
                        torch.testing.assert_close(out, q.flatten(1))

    def test_nope_prefill_uses_paged_wrapper(self):
        backend = mla.FlashInferMLAAttnBackend.__new__(mla.FlashInferMLAAttnBackend)
        backend.prefill_wrapper_paged = object()
        backend.indices_updater_prefill = Mock()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            spec_info=None,
            extend_prefix_lens=torch.zeros(1, dtype=torch.int32),
            extend_prefix_lens_cpu=[0],
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
            seq_lens_sum=4,
            attn_dcp_metadata=None,
            iteration_ids=None,
        )
        with patch.object(mla, "get_exec") as config:
            config.return_value.kernel.flashinfer_mla_disable_ragged = False
            for rope in [0, 64]:
                backend.qk_rope_head_dim = rope
                backend.init_forward_metadata(batch)
                self.assertEqual(backend.forward_metadata.use_ragged, rope != 0)
                kwargs = backend.indices_updater_prefill.update.call_args.kwargs
                self.assertEqual(kwargs["use_ragged"], rope != 0)


if __name__ == "__main__":
    unittest.main()
