import copy
import unittest
from types import SimpleNamespace

import torch
from sglang.srt.speculative.mtp_prefix_contract import (
    MTPLinearResidual, normalize_residual_config, validate_config,
)


class LinearResidualTest(unittest.TestCase):
    def test_formula_and_untouched_slots(self):
        torch.manual_seed(7)
        module = MTPLinearResidual(64, 1e-6)
        for batch in (1, 2, 8, 32):
            x, h = torch.randn(batch, 8, 64), torch.randn(batch, 64)
            actual = module(x, h)
            norm = h * (h.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            expected = x.clone()
            expected[:, 1] += torch.nn.functional.linear(norm, module.proj.weight)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(set(module.state_dict()), {'proj.weight'})

    def test_shape_rejected(self):
        module = MTPLinearResidual(64, 1e-6)
        with self.assertRaises(ValueError):
            module(torch.randn(1, 7, 64), torch.randn(1, 64))

    def test_export_contract(self):
        cfg = dict(mtp_prefix=True, mtp_t1_residual=True, mtp_hidden_only=True,
            mtp_drop_anchor=False, mtp_t1_fusion=False, known_prefix_tokens=2,
            block_size=8, mtp_t1_input_slot=1, input_layout=['A','T1']+['MASK']*6,
            mtp_hidden_index_relative_to_T1=-2, target_context_end_offset=0,
            context_kv_boundary='strictly_before_anchor', block_attention='bidirectional',
            swa_window_size=2048, inference_requires_t1_residual_adapter=True,
            draft_layer_context_windows=[2048]*5, mtp_injection_mode='t1_linear_residual',
            mtp_prefix_injection='add_to_t1_input_embedding', mtp_t1_residual_type='linear',
            mtp_prefix_activation='none', mtp_prefix_eps=1e-6,
            mtp_proposal_token_count=1, dflash_proposal_token_count=6,
            target_kv_layer_ids=[], legacy_double_mlp_norm=False, target_layer_ids=[5,19,33,47,61])
        model = SimpleNamespace(dflash_config=cfg, is_causal=False, num_hidden_layers=5,
            hidden_size=5120, block_size=8, head_dim=128, num_target_layers=64,
            rms_norm_eps=1e-6, rope_theta=10000000, partial_rotary_factor=1.,
            layer_types=['full_attention']*5)
        normalized = normalize_residual_config(model)
        validate_config(normalized)
        self.assertEqual(cfg['mtp_injection_mode'], 't1_linear_residual')
        for key, bad in [('mtp_prefix_activation','silu'), ('swa_window_size',4096),
                         ('mtp_t1_input_slot',0), ('mtp_hidden_only',False)]:
            changed = copy.deepcopy(model)
            changed.dflash_config[key] = bad
            with self.assertRaises(ValueError):
                validate_config(normalize_residual_config(changed))


if __name__ == '__main__':
    unittest.main()
