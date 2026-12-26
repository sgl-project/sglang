"""`--enable-mamba-cache-stochastic-rounding` keys the GDN state rounding with
`ForwardBatch.mamba_sr_keys`, kept apart from the KV-canary token oracle's
`rids_int`: with both on, a seeded request keeps its rounding key across request
IDs and the oracle still sees its request-ID hash.

    python -m pytest test/registered/unit/model_executor/test_gdn_stochastic_rounding_keys.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNStateStochasticRounding
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor import input_buffers
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    build_decode_registry,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    _hash_rids_to_tensor,
    _stable_hash_str_to_i64,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _req(rid, seed=None):
    return SimpleNamespace(
        rid=rid,
        lora_id=None,
        token_type_ids=None,
        bidir_prefix_len=-1,
        bootstrap_room=None,
        sampling_params=SimpleNamespace(sampling_seed=seed),
        kv=SimpleNamespace(kv_committed_len=0),
        extend_is_final=True,
        eviction_request=None,
    )


def _runner():
    return SimpleNamespace(
        device="cpu",
        is_draft_worker=False,
        model_config=SimpleNamespace(
            requires_mm_token_modalities=False, model_is_mrope=False
        ),
        runner_ids=SimpleNamespace(
            own_plan=lambda _b: SimpleNamespace(bind=lambda _b, _r, cols=None: None)
        ),
        prefill_attention_backend_str="torch_native",
        ngram_embedding_manager=SimpleNamespace(enabled=False),
        lora_manager=None,
        attn_backend=SimpleNamespace(
            get_cpu_graph_seq_len_fill_value=lambda: 1,
            get_cuda_graph_seq_len_fill_value=lambda: 1,
        ),
    )


def _forward_batch(reqs):
    lens = [2] * len(reqs)
    batch = ScheduleBatch(
        reqs=reqs,
        device="cpu",
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.arange(sum(lens)),
        req_pool_indices=torch.arange(len(reqs)),
        seq_lens=torch.tensor(lens),
        seq_lens_cpu=torch.tensor(lens),
        seq_lens_sum=sum(lens),
        out_cache_loc=torch.arange(sum(lens)),
        extend_lens=lens,
        prefix_lens=[0] * len(reqs),
        extend_num_tokens=sum(lens),
        sampling_info=SimpleNamespace(),
    )
    forward_batch = ForwardBatch.init_new(
        batch,
        _runner(),
        capture_hidden_mode=CaptureHiddenMode.NULL,
        return_hidden_states_before_norm=False,
    )
    return batch, forward_batch


class TestGDNStochasticRoundingKeys(CustomTestCase):
    def _install(self, sr):
        override = get_context().override_server_args(
            device="cpu", enable_mamba_cache_stochastic_rounding=sr
        )
        override.install()
        self.addCleanup(override.restore)

    def test_seeded_key_survives_token_oracle(self):
        self._install(sr=True)
        with envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.override(True):
            batch_a, fb_a = _forward_batch([_req("rid-a", seed=7), _req("x")])
            batch_b, fb_b = _forward_batch([_req("rid-b", seed=7), _req("y")])

        # The seeded row keeps its key across request IDs; unseeded rows do not.
        seed_key = _stable_hash_str_to_i64("seed:7")
        self.assertEqual(fb_a.mamba_sr_keys[0].item(), seed_key)
        self.assertEqual(fb_b.mamba_sr_keys[0].item(), seed_key)
        self.assertNotEqual(fb_a.mamba_sr_keys[1].item(), fb_b.mamba_sr_keys[1].item())
        # The oracle keeps its request-ID hash, on the batch and the sampler.
        for batch, fb, rids in (
            (batch_a, fb_a, ["rid-a", "x"]),
            (batch_b, fb_b, ["rid-b", "y"]),
        ):
            expected = _hash_rids_to_tensor(rids=rids, device="cpu")
            torch.testing.assert_close(fb.rids_int, expected)
            torch.testing.assert_close(batch.sampling_info.rids_int, expected)
        self.assertNotEqual(fb_a.rids_int[0].item(), fb_b.rids_int[0].item())

    def test_keys_unset_when_flag_off(self):
        self._install(sr=False)
        with envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.override(True):
            _, fb = _forward_batch([_req("rid-a", seed=7)])
        self.assertIsNone(fb.mamba_sr_keys)
        torch.testing.assert_close(
            fb.rids_int, _hash_rids_to_tensor(rids=["rid-a"], device="cpu")
        )

    def test_keys_set_without_token_oracle(self):
        self._install(sr=True)
        with envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.override(False):
            _, fb = _forward_batch([_req("rid-a", seed=7), _req("rid-b")])
        self.assertIsNone(fb.rids_int)
        self.assertEqual(
            fb.mamba_sr_keys.tolist(),
            [_stable_hash_str_to_i64("seed:7"), _stable_hash_str_to_i64("rid:rid-b")],
        )

    def test_padding_keeps_keys_out_of_sampling_info(self):
        self._install(sr=True)
        with envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.override(True):
            batch, fb = _forward_batch([_req("rid-a", seed=7), _req("x")])
            sr_keys = fb.mamba_sr_keys.tolist()
            fb._pad_inputs_to_size(_runner(), num_tokens=6, bs=3)
        self.assertEqual(fb.mamba_sr_keys.tolist(), sr_keys + [0])
        oracle = _hash_rids_to_tensor(rids=["rid-a", "x"], device="cpu").tolist()
        self.assertEqual(fb.rids_int.tolist(), oracle + [0])
        self.assertIs(batch.sampling_info.rids_int, fb.rids_int)
        self.assertFalse(hasattr(batch.sampling_info, "mamba_sr_keys"))

    def test_decode_registry_copies_keys(self):
        input_buffers._forward_input_buffer_pool.clear()
        self.enterContext(get_parallel().override(max_ep_size=None, num_dp_ranks=1))
        src = SimpleNamespace(
            input_ids=torch.zeros(8, dtype=torch.int64),
            positions=torch.zeros(8, dtype=torch.int64),
            out_cache_loc=torch.zeros(8, dtype=torch.int64),
            req_pool_indices=torch.zeros(4, dtype=torch.int64),
            seq_lens=torch.full((4,), 5, dtype=torch.int64),
            seq_lens_cpu=torch.full((4,), 5, dtype=torch.int64),
            mrope_positions=torch.zeros((3, 8), dtype=torch.int64),
            global_num_tokens_gpu=torch.zeros(1, dtype=torch.int32),
            global_num_tokens_for_logprob_gpu=torch.zeros(1, dtype=torch.int32),
            mamba_sr_keys=torch.zeros(4, dtype=torch.int64),
        )
        reg = build_decode_registry(
            device=torch.device("cpu"),
            max_bs=4,
            max_num_token=8,
            seq_len_fill_value=5,
            cache_loc_dtype=torch.int64,
            source=src,
        )
        self.assertFalse(reg.has_slot("rids_int"))
        fb = SimpleNamespace(
            batch_size=2,
            mamba_sr_keys=torch.tensor([31, 32], dtype=torch.int64),
            rids_int=torch.tensor([41, 42], dtype=torch.int64),
        )
        reg.fill_from(fb, raw_bs=2, padded_bs=4, raw_num_tokens=2, padded_num_tokens=4)
        self.assertEqual(src.mamba_sr_keys.tolist(), [31, 32, 0, 0])

    def test_sr_kwargs_reads_mamba_sr_keys(self):
        mamba = SimpleNamespace(
            enable_mamba_cache_stochastic_rounding=True,
            enable_linear_replayssm=False,
            enable_int8_mamba_checkpoint=False,
            mamba_cache_philox_rounds=10,
        )
        with (
            patch.object(
                gdn_backend, "get_exec", return_value=SimpleNamespace(mamba=mamba)
            ),
            patch.object(
                gdn_backend, "get_device", return_value=SimpleNamespace(random_seed=1)
            ),
            patch.object(gdn_backend, "linear_attn_tp_rank", return_value=0),
            patch.object(gdn_backend, "rank0_log"),
        ):
            sr = GDNStateStochasticRounding(
                ssm_dtype=torch.bfloat16,
                backends=SimpleNamespace(
                    decode=SimpleNamespace(is_triton=lambda: True)
                ),
                kernel_dispatcher=SimpleNamespace(
                    supports_packed_decode=True, verify_kernel=None, extend_kernel=None
                ),
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
            )
        layer = SimpleNamespace(layer_id=0, num_v_heads=4)
        keys = torch.tensor([5, 6], dtype=torch.int64)
        fb = SimpleNamespace(
            mamba_sr_keys=keys,
            rids_int=torch.tensor([7, 8], dtype=torch.int64),
            positions=torch.tensor([0, 1]),
        )
        self.assertIs(sr.kwargs(fb, layer)["sr_key"], keys)
        fb = SimpleNamespace(
            mamba_sr_keys=None,
            rids_int=torch.tensor([7, 8], dtype=torch.int64),
            positions=torch.tensor([0, 1]),
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
        )
        with self.assertRaisesRegex(RuntimeError, "mamba_sr_keys is None"):
            sr.kwargs(fb, layer)


if __name__ == "__main__":
    unittest.main()
