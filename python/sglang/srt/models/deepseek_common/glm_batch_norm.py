"""SM103 paired GLM NoPE RMSNorm for MTP5 TP4, 1-5 local requests."""
import ctypes
from functools import lru_cache

import torch


SOURCE = r"""
using u16 = unsigned short;
using u32 = unsigned int;
__device__ __forceinline__ u16 bfloat(float x) {
    u16 r; asm("cvt.rn.bf16.f32 %0,%1;":"=h"(r):"f"(x)); return r;
}
__device__ __forceinline__ float f32(u16 x) {
    return __uint_as_float(((u32)x)<<16);
}
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;":::"memory");
}
__device__ __forceinline__ void pdl_done() {
    asm volatile("griddepcontrol.launch_dependents;":::"memory");
}
// Each warp covers 512 columns. Warps 0-2 cooperate on Q, warp 3
// normalizes KV independently. Both outputs stay dense as expected
// by the low-M GEMMs and H146.
extern "C" __global__ __launch_bounds__(128)
void glm_mtp_pair_norm(const u16* __restrict__ raw, const u16* __restrict__ qw,
              const u16* __restrict__ kw, u16* __restrict__ q,
              u16* __restrict__ k, float epsq, float epsk) {
    __shared__ float partial[3];
    const int t=threadIdx.x, w=t>>5, l=t&31, r=blockIdx.x;
    const bool kv=w==3;
    const int col=(kv ? l:t)*16;
    const u16* weights = (kv ? kw:qw)+col;
    u16* out = kv ? k+r*512+col : q+r*1536+col;
    union B {uint4 v[2]; u16 h[16];};
    B g, a, y;
    g.v[0]=*reinterpret_cast<const uint4*>(weights);
    g.v[1]=*reinterpret_cast<const uint4*>(weights+8);
    pdl_wait();
    const u16* x=raw+r*2048+t*16;
    a.v[0]=*reinterpret_cast<const uint4*>(x);
    a.v[1]=*reinterpret_cast<const uint4*>(x+8);
    float s0=0.f,s1=0.f;
    #pragma unroll
    for(int j=0;j<16;j+=2) {
        float x0=f32(a.h[j]),x1=f32(a.h[j+1]);
        s0=fmaf(x0,x0,s0); s1=fmaf(x1,x1,s1);
    }
    float s=s0+s1;
    #pragma unroll
    for(int i=16;i>0;i>>=1) s+=__shfl_xor_sync(0xffffffffu,s,i);
    if(!kv && l==0) partial[w]=s;
    __syncthreads();
    if(!kv) s=(partial[0]+partial[1])+partial[2];
    float inv=rsqrtf(s*(kv? 1.f/512.f:1.f/1536.f)+(kv ? epsk:epsq));
    #pragma unroll
    for(int j=0;j<16;++j) y.h[j]=bfloat(f32(a.h[j])*f32(g.h[j])*inv);
    reinterpret_cast<uint4*>(out)[0]=y.v[0];
    reinterpret_cast<uint4*>(out)[1]=y.v[1];
    pdl_done();
}
"""


@lru_cache(None)
def kernel():
    from sgl_nvidia_mega.common import jit

    cubin = jit.compile_source(SOURCE, "glm_mtp_pair_norm", "sm_103a", ("-std=c++17",))
    return jit.load(cubin, "glm_mtp_pair_norm", (128, 1, 1), 0)


def pair_norm(raw, qw, kw, epsq, epsk):
    from sgl_nvidia_mega.common import jit

    n = raw.shape[0]
    q = raw.new_empty((n, 1536))
    kv = raw.new_empty((n, 512))
    args = [jit.pointer(t) for t in (raw, qw, kw, q, kv)]
    args += [ctypes.c_float(epsq), ctypes.c_float(epsk)]
    jit.launch(kernel(), (n, 1, 1), args, torch.cuda.current_stream().cuda_stream)
    return q, kv


def _norm_ok(norm, size, device):
    from sglang.srt.layers.layernorm import RMSNorm
    return (
        type(norm) is RMSNorm
        and norm.has_weight
        and norm.use_jit_rmsnorm
        and not norm.cast_x_before_out_mul
        and getattr(norm, "_quant_linear", None) is None
        and norm.variance_size_override is None
        and norm.override_orig_dtype is None
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.device == device
        and norm.weight.shape == (size,)
        and norm.weight.is_contiguous()
        and norm.weight.data_ptr() % 16 == 0
    )


def prepare_model(model):
    import logging
    from sglang.srt.runtime_context import get_exec, get_parallel

    p = get_parallel()
    if (
        get_exec().deterministic.enable_deterministic_inference
        or (p.attn_tp_size, p.attn_dcp_size) != (4, 1)
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 3)
    ):
        return
    count = 0
    for layer in getattr(getattr(model, "model", model), "layers", []):
        a = getattr(layer, "self_attn", None)
        if a is None or not getattr(a, "use_dsa", False) or getattr(a, "is_nextn", False):
            continue
        a._tp4_batch_pair = False
        if (a.q_lora_rank, a.kv_lora_rank, a.qk_rope_head_dim) != (1536, 512, 0):
            continue
        if a.rotary_emb is not None or getattr(a, "alt_stream", None) is None:
            continue
        qw = a.q_a_layernorm.weight
        if not qw.is_cuda or not _norm_ok(a.q_a_layernorm, 1536, qw.device):
            continue
        if not _norm_ok(a.kv_a_layernorm, 512, qw.device):
            continue
        kernel()
        a._tp4_batch_pair = True
        count += 1
    logging.getLogger(__name__).warning(
        "GLM SM103 TP4 batched verify RMSNorm prepared on %d target layers", count
    )
