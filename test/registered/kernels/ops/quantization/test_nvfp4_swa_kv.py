import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import NVFP4KVCacheMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import is_sm120_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.quant_ref_utils import nvfp4_kv_quantize
from sglang.test.test_utils import published_topology

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _backend(args):
    method = NVFP4KVCacheMethod(
        num_layers=4, device="cuda", page_size=64, native_flashinfer_prefill=True
    )
    method.k_scales_gpu[1] = method.k_scales_float[1] = 0.125
    method.v_scales_gpu[1] = method.v_scales_float[1] = 0.25
    pool = SWAKVPool(
        size=4608,
        size_swa=2304,
        page_size=64,
        dtype=torch.float4_e2m1fn_x2,
        head_num=2,
        head_dim=128,
        swa_attention_layer_ids=[0, 2],
        full_attention_layer_ids=[1, 3],
        device="cuda",
        quant_method=method,
        swa_dtype=torch.bfloat16,
    )
    allocator = SWATokenToKVPoolAllocator(
        pool.size, pool.size_swa, pool.page_size, pool.dtype, "cuda", pool, False
    )
    reqs = ReqToTokenPool(2, 2304, "cuda", False)
    swa = torch.arange(64, 64 + pool.size_swa, device="cuda")
    full = swa + pool.size_swa
    reqs.req_to_token[1:] = full
    reqs.req_to_token[2, 128:144] = full[2176:2192]
    pool.full_to_swa_index_mapping[full] = swa
    ids = RunnerIds(
        req_to_token=reqs.req_to_token,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=pool,
        page_size=64,
        device="cuda",
    )
    runner = SimpleNamespace(
        server_args=args,
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=pool.dtype,
        req_to_token_pool=reqs,
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=allocator,
        runner_ids=ids,
        page_size=64,
        sliding_window_size=2047,
        prefill_attention_backend_str="flashinfer",
        decode_attention_backend_str="trtllm_mha",
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[]),
            num_attention_heads=4,
            get_max_num_attention_heads=lambda: 4,
            get_num_kv_heads=lambda tp, dcp: 2,
            head_dim=128,
            is_multimodal=False,
            is_encoder_decoder=False,
        ),
    )
    return FlashInferAttnBackend(runner), full, swa


def _extend(backend, layer, prefixes, width, q, k, v):
    table = backend.req_to_token_pool.req_to_token
    loc = torch.cat(
        [table[i + 1, p : p + width] for i, p in enumerate(prefixes)]
    ).long()
    seq = [p + width for p in prefixes]
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(seq),
        input_ids=None,
        req_pool_indices=torch.arange(1, len(seq) + 1, device="cuda"),
        seq_lens=torch.tensor(seq, device="cuda"),
        seq_lens_cpu=torch.tensor(seq),
        seq_lens_sum=sum(seq),
        out_cache_loc=loc,
        extend_prefix_lens=torch.tensor(prefixes, device="cuda"),
        extend_prefix_lens_cpu=prefixes,
        extend_seq_lens_cpu=[width] * len(seq),
    )
    batch.iteration_ids = backend.runner_ids.plan(
        req_pool_indices=batch.req_pool_indices,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=batch.seq_lens_cpu,
        write_virtual=loc,
    )
    backend.init_forward_metadata(batch)
    idx = torch.cat([torch.arange(p, p + width, device="cuda") for p in prefixes])
    return backend.forward_extend(
        q.expand(len(idx), -1, -1), k[idx], v[idx], layer, batch
    )


@pytest.mark.skipif(not is_sm120_supported(), reason="requires SM12x")
@pytest.mark.parametrize("paged", [False, True])
@torch.inference_mode()
def test_nvfp4_swa_prefix(paged):
    with published_topology(
        kv_cache_dtype="nvfp4",
        prefill_kv_cache_dequant_dtype="nvfp4",
        prefill_attention_backend="flashinfer",
        decode_attention_backend="trtllm_mha",
    ) as args:
        backend, full, swa = _backend(args)
        backend.use_paged = paged
        pool = backend.token_to_kv_pool
        k = torch.full((2128, 2, 128), -0.75, device="cuda", dtype=torch.bfloat16)
        k[:128] = 0.75
        v = k.roll(64, 0)
        q = torch.full((1, 4, 128), 0.25, device="cuda", dtype=torch.bfloat16)
        for layer_id, window in [(2, 2047), (3, -1)]:
            layer = RadixAttention(
                4, 128, 128**-0.5, 2, layer_id, sliding_window_size=window
            )
            _extend(backend, layer, [0], 2048, q, k, v)
            _extend(backend, layer, [2048], 64, q, k, v)
            out = _extend(backend, layer, [2112, 128], 16, q, k, v)
            starts = torch.tensor([2112, 128], device="cuda")
            pos = (starts[:, None] + torch.arange(16, device="cuda")).reshape(-1, 1)
            keys = torch.arange(2128, device="cuda")
            mask = keys <= pos
            if window > 0:
                mask &= keys >= pos - window
            scores = q[:, 0].float() @ k[:, 0].float().T * layer.scaling
            ref = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v[:, 0].float()
            torch.testing.assert_close(
                out.view(32, 4, 128).float(),
                ref[:, None].expand(-1, 4, -1),
                atol=0.005,
                rtol=0.005,
            )

        k4, v4, ks, vs = pool.full_kv_pool.get_raw_kv_buffer(1)
        k16, v16 = pool.swa_kv_pool.get_kv_buffer(1)
        for data, packed, sf, plain in [(k, k4, ks, k16), (v, v4, vs, v16)]:
            codes, blocks = nvfp4_kv_quantize(
                data.flatten(0, 1), torch.ones(1, device="cuda")
            )
            rows = full[: len(data)]
            assert torch.equal(packed[rows].flatten(0, 1), codes)
            assert torch.equal(sf.view(torch.uint8)[rows].flatten(0, 1), blocks)
            assert plain.dtype == torch.bfloat16
            assert torch.equal(plain[swa[: len(data)]], data)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
