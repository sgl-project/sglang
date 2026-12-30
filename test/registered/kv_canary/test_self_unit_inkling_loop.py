"""Exercise KV checks on a looped layer through the full FA4 prefill graph."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
    VIOLATION_FIELD_FAIL_REASON_BITS,
    VIOLATION_FIELD_KERNEL_KIND,
    VIOLATION_FIELD_SLOT_IDX,
    FailReason,
)
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")


class TestInklingLoop(CustomTestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
        "FA4 full-prefill Inkling2 loop check requires Hopper or Blackwell",
    )
    def test_real_inkling2_varloop_share_cache_fa4_full_prefill_cg(self) -> None:
        """Exercise a real tiny variable-loop Inkling2 model (2 passes,
        --inkling2-loop-share-cache) through TpModelWorker, FA4, and the
        production full-prefill CUDA graph runner in an isolated subprocess."""
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy,sys; runpy.run_path(sys.argv[1])['_run_loop']()",
                __file__,
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Real Inkling2 shared-loop check failed:\nSTDOUT:\n{proc.stdout[-3000:]}\n"
            f"STDERR:\n{proc.stderr[-3000:]}",
        )
        self.assertIn("REAL_INKLING2_LOOP_SHARE_CACHE_PASS", proc.stdout)


def _run_loop() -> None:
    """Run the two-pass loop in a fresh process with its own distributed context."""
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed import bootstrap
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_open_port

    config = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 2,
        "text_config": {
            "model_max_length": 4096,
            "torch_dtype": "bfloat16",
            "hidden_size": 512,
            "num_hidden_layers": 4,
            "vocab_size": 1024,
            "unpadded_vocab_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 128,
            "q_bias": False,
            "o_bias": False,
            "log_scaling_n_floor": 128000,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06,
            "pre_norm_pre_affine": False,
            "final_norm_pre_affine": False,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [2, 3],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "swa_head_dim": 128,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "sliding_window_size": 128,
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": True,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 0,
            "intermediate_size": 256,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 2,
                "gate_rank": 16,
                "is_varloop": True,
            },
        },
    }

    with tempfile.TemporaryDirectory(prefix="inkling2_varloop_") as model_dir:
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        nccl_port = get_open_port()
        server_args = ServerArgs(
            model_path=model_dir,
            skip_tokenizer_init=True,
            load_format="dummy",
            dtype="bfloat16",
            attention_backend="fa4",
            page_size=128,
            cuda_graph_backend_prefill="full",
            cuda_graph_bs_prefill=[16],
            cuda_graph_backend_decode="disabled",
            max_running_requests=4,
            max_total_tokens=4096,
            swa_full_tokens_ratio=0.5,
            context_length=512,
            mem_fraction_static=0.35,
            inkling2_loop_share_cache=True,
            kv_canary="log",
            kv_canary_real_data="all",
            disable_flashinfer_autotune=True,
            skip_server_warmup=True,
            random_seed=42,
        )
        publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        try:
            model_config = ModelConfig.from_server_args(server_args)
            bootstrap.init_parallel_runtime(
                server_args=server_args, device="cuda", dist_port=nccl_port
            )
            bootstrap.init_layer_runtime(model_config=model_config)
            worker = TpModelWorker(
                server_args=server_args, gpu_id=0, nccl_port=nccl_port
            )
            worker.alloc_memory_pool()
            worker.init_attention_backends()
            runner = worker.model_runner
            model = runner.model
            manager = runner.canary_manager
            assert manager is not None
            assert model.text_config.cache_layer_id(
                2, 0
            ) == model.text_config.cache_layer_id(2, 1)

            swa_band = next(b for b in manager._bands if b.kind is PoolKind.SWA)
            swa_k_buf = runner.token_to_kv_pool.swa_kv_pool.k_buffer[0]
            assert swa_band.real_kv_sources[0].tensor.data_ptr() == swa_k_buf.data_ptr()

            device = torch.device("cuda")
            swa_k_u8 = swa_k_buf.view(torch.uint8).view(swa_k_buf.shape[0], -1)
            swa_k_col0 = swa_k_u8[:, 0]
            # These device controls can change between replays of one graph.
            slot = torch.zeros(1, dtype=torch.int64, device=device)
            mask = torch.zeros(1, dtype=torch.uint8, device=device)
            observed = torch.zeros(2, dtype=torch.uint8, device=device)
            pass_visits: list[int] = []

            layer2 = model.llm.layers[2]
            orig_layer2_forward = layer2.forward

            def wrapped_layer2_forward(*args, **kwargs):
                pass_idx = kwargs.get("pass_idx", 0)
                pass_visits.append(pass_idx)
                out = orig_layer2_forward(*args, **kwargs)
                if pass_idx == 0:
                    before = swa_k_col0.index_select(0, slot)
                    swa_k_col0.index_copy_(0, slot, before ^ mask)
                    observed[:1].copy_(before)
                    observed[1:].copy_(swa_k_col0.index_select(0, slot))
                return out

            layer2.forward = wrapped_layer2_forward
            worker.init_cuda_graphs()
            manager.mark_init_finished()
            assert runner.prefill_cuda_graph_runner is not None
            assert runner.prefill_cuda_graph_runner.prefill_backend_name == "full"
            assert 0 in pass_visits and 1 in pass_visits

            log = manager._device_state.violation_log
            log.violation_write_index.zero_()

            def check_violation(expected_slot, tag, reason):
                records = log.violation_ring[
                    : int(log.violation_write_index.item())
                ].cpu()
                assert any(
                    row[VIOLATION_FIELD_SLOT_IDX] == expected_slot
                    and row[VIOLATION_FIELD_KERNEL_KIND] == int(tag)
                    and row[VIOLATION_FIELD_FAIL_REASON_BITS] & int(reason)
                    for row in records.tolist()
                ), (expected_slot, tag, reason, records)
                log.violation_write_index.zero_()

            req_pool = runner.req_to_token_pool
            allocator = runner.token_to_kv_pool_allocator
            req_idx = 1

            def extend(prefix_len, full_slots):
                n = full_slots.numel()
                seq_len = prefix_len + n
                positions = torch.arange(prefix_len, seq_len, device=device)
                lengths = torch.tensor([seq_len], dtype=torch.int32)
                req_pool.req_to_token[req_idx, prefix_len:seq_len] = full_slots
                fb = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    input_ids=positions + 10,
                    req_pool_indices=torch.tensor([req_idx], device=device),
                    seq_lens=lengths.to(device),
                    orig_seq_lens=lengths.to(device),
                    seq_lens_cpu=lengths,
                    seq_lens_sum=seq_len,
                    out_cache_loc=full_slots,
                    extend_num_tokens=n,
                    extend_seq_lens=torch.tensor([n], dtype=torch.int32, device=device),
                    extend_prefix_lens=torch.tensor(
                        [prefix_len], dtype=torch.int32, device=device
                    ),
                    extend_start_loc=torch.tensor(
                        [0], dtype=torch.int32, device=device
                    ),
                    extend_seq_lens_cpu=[n],
                    extend_prefix_lens_cpu=[prefix_len],
                    extend_logprob_start_lens_cpu=[0],
                    positions=positions,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    global_num_token_non_padded_cpu=n,
                )
                plan = runner.runner_ids.own_plan(fb)
                plan.bind(fb, runner.runner_ids)
                out = runner.forward(fb)
                assert out.can_run_graph
                manager.drain()

            def alloc_16(prefix_len: int, last_loc: torch.Tensor) -> torch.Tensor:
                prefix = torch.tensor([prefix_len])
                seq = prefix + 16
                return allocator.alloc_extend(
                    prefix_lens=prefix.to(device),
                    prefix_lens_cpu=prefix,
                    seq_lens=seq.to(device),
                    seq_lens_cpu=seq,
                    last_loc=last_loc,
                    extend_num_tokens=16,
                )

            slots1 = alloc_16(0, torch.tensor([-1], dtype=torch.int64, device=device))
            slots2 = alloc_16(16, slots1[-1:])
            mapping = runner.token_to_kv_pool.full_to_swa_index_mapping
            extend(0, slots1)

            # Run identical inputs twice. The pass-0 flip must execute, and
            # pass 1 must restore the entire K row to the clean result.
            new = int(mapping[slots2[0]].item())
            slot.fill_(new)
            extend(16, slots2)
            clean = swa_k_u8[new].clone()
            assert log.violation_write_index.item() == 0
            mask.fill_(0x5A)
            extend(16, slots2)
            before, after = observed.tolist()
            assert before ^ after == 0x5A, (before, after)
            assert torch.equal(swa_k_u8[new], clean)
            assert log.violation_write_index.item() == 0

            # A prefix row survives both visits. A flip between visits must
            # be caught in this very replay, at the exact SWA slot.
            cached = int(mapping[slots1[5]].item())
            slot.fill_(cached)
            mask.fill_(1)
            extend(16, slots2)
            mismatch = FailReason.VERIFY_REAL_KV_HASH_MISMATCH
            check_violation(cached, CanaryLaunchTag.TAIL_SWA, mismatch)
            mask.zero_()
            swa_k_col0[cached] ^= 1

            # Check the sealed extension on the next forward in both bands.
            slots3 = alloc_16(32, slots2[-1:])

            extend(32, slots3)
            assert log.violation_write_index.item() == 0
            swa_k_col0[new] ^= 1
            extend(32, slots3)
            check_violation(new, CanaryLaunchTag.TAIL_SWA, mismatch)
            swa_k_col0[new] ^= 1

            full = next(b for b in manager._bands if b.kind is PoolKind.FULL)
            full_slot = int(slots2[3].item())
            full_k = full.real_kv_sources[0].tensor.view(torch.uint8)
            full_byte = full_k[full_slot].view(-1)[:1]
            full_byte.bitwise_xor_(1)
            extend(32, slots3)
            check_violation(full_slot, CanaryLaunchTag.TAIL_FULL, mismatch)
            full_byte.bitwise_xor_(1)

            full.labels.view(torch.int64)[full_slot, CANARY_FIELD_PREV_HASH] ^= 1
            extend(32, slots3)
            check_violation(
                full_slot,
                CanaryLaunchTag.HEAD_FULL,
                FailReason.VERIFY_CHAIN_HASH_MISMATCH,
            )
            print("REAL_INKLING2_LOOP_SHARE_CACHE_PASS", flush=True)
        finally:
            reset_context()


if __name__ == "__main__":
    unittest.main()
