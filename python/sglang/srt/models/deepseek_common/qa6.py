"""Six-token NoPE verify Q/KV projection and RMS normalization for SM103."""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache

import torch

from sglang.srt.presets.glm53_flash import TP4_C1, TP8_C1, TP16_C1


SOURCE = r"""
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

// Four warps compute four contiguous K=1024 stripes. Every MMA and
// the final four-way addition use the serving fused_a order.
__device__ __forceinline__ u32 addr(const void* ptr) {
    return (u32)__cvta_generic_to_shared(ptr);
}
__device__ __forceinline__ void init(u32 b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(b):"memory");
}
__device__ __forceinline__ void expect(u32 b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(bytes):"memory");
}
__device__ __forceinline__ void wait(u32 b) {
    asm volatile("{.reg .pred p; WM: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra WM;}"
                 ::"r"(b):"memory");
}
__device__ __forceinline__ void load_tx(u32 dst, const void *src, int n, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 ::"r"(dst),"l"(src),"r"(n),"r"(bar):"memory");
}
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
__device__ __forceinline__ float4 mma(uint4 a, uint2 b, float4 d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 :"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
                 :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
    return d;
}
constexpr int A_BYTES = 131072, B_PITCH = 8208;
constexpr int B_BYTES = B_PITCH * 8, RED_BYTES = 4 * 32 * 16;
constexpr int STEPS = 64 / UK, GROUP_BYTES = 512 * UK * 4;

extern "C" __global__ __launch_bounds__(160,1)
void qa6_tma(const u16* __restrict__ x, const unsigned char* __restrict__ packed,
             u16* __restrict__ out) {
    extern __shared__ __align__(128) unsigned char sm[];
    int t = threadIdx.x, w = t>>5, l = t&31;
    u32 base = addr(sm), bars = base+A_BYTES+B_BYTES+RED_BYTES;
    u32 xbar = bars+STEPS*8;
    if (t==128) {
        init(xbar);
        #pragma unroll
        for (int j=0;j<STEPS;++j) init(bars+8*j);
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
    }
    __syncthreads();
    if (w==4) {
        if (l==0) {
            // Preload the packed stripe weights under the preceding all-reduce.
            const unsigned char* src=packed+blockIdx.x*A_BYTES;
            #pragma unroll
            for (int j=0;j<STEPS;++j) {
                expect(bars+8*j,GROUP_BYTES);
                load_tx(base+j*GROUP_BYTES,src+j*GROUP_BYTES,GROUP_BYTES,bars+8*j);
            }
            pdl_wait();
            expect(xbar,6*8192);
            #pragma unroll
            for (int j=0;j<6;++j) load_tx(base+A_BYTES+j*B_PITCH,x+j*4096,8192,xbar);
        }
        return;
    }

    // Each A fragment is one 16-byte vector per lane. Each thread reads
    // 2 + 2 BF16 values. The two unused MMA columns alias valid rows.
    const u32 xb = base + A_BYTES + ((l>>2)%6)*B_PITCH + w*2048 + (l&3)*4;
    float4 d = make_float4(0.f,0.f,0.f,0.f);
    wait(xbar);
    #pragma unroll
    for(int j=0;j<STEPS;++j) {
        uint4 a[UK];
        uint2 b[UK];
        wait(bars+j*8);
        #pragma unroll
        for(int u=0;u<UK;++u){
            u32 ptr = base+j*GROUP_BYTES+((w*UK+u)*32+l)*16;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":
                "=r"(a[u].x),"=r"(a[u].y),"=r"(a[u].z),"=r"(a[u].w):"r"(ptr));
            u32 q = xb+(j*UK+u)*32;
            asm volatile("ld.shared.u32 %0,[%2]; ld.shared.u32 %1,[%2+16];":
                "=&r"(b[u].x),"=r"(b[u].y):"r"(q));
        }
        #pragma unroll
        for(int u=0;u<UK;++u) d=mma(a[u],b[u],d);
    }
    float4* red = reinterpret_cast<float4*>(sm+A_BYTES+B_BYTES);
    red[t]=d;
    asm volatile("bar.sync 1,128;":::"memory");
    if (w==0) {
        #pragma unroll
        for(int i=1;i<4;++i) {
            float4 v=red[32*i+l];
            d.x+=v.x; d.y+=v.y; d.z+=v.z; d.w+=v.w;
        }
        const int col=blockIdx.x*16+(l>>2);
        const int row=2*(l&3);
        if(row<6) {
            u16* dest=out+col+row*2048;
            dest[0]=bfloat(d.x); dest[2048]=bfloat(d.y);
            dest[8]=bfloat(d.z); dest[2056]=bfloat(d.w);
        }
    }
    pdl_done();
}

// Each warp covers 512 columns. Warps 0-2 cooperate on Q, warp 3
// normalizes KV independently. Both outputs stay dense as expected
// by the low-M GEMMs and H146.
extern "C" __global__ __launch_bounds__(128)
void qa6_norm(const u16* __restrict__ raw, const u16* __restrict__ qw,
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


def pack(w, uk):
    assert w.shape == (2048,4096) and w.dtype == torch.bfloat16
    # [block,im,il,w,step,u,kh,kl,pair] -> [block,step,w,u,il,kl,kh,im,pair].
    # il/kl select the lane, kh/im the 32-bit MMA source register.
    return w.view(128,2,8,4,64//uk,uk,2,4,2).permute(0,4,3,5,2,7,6,1,8).contiguous()


@lru_cache(None)
def kernels(uk):
    from sgl_nvidia_mega.common import jit
    assert uk in (4,8,16)
    settings = ("-std=c++17",f"-DUK={uk}")
    cubin=jit.compile_source(SOURCE,f"qa6_tma_{uk}","sm_103a",settings)
    size=131072+8208*8+2048+8*(64//uk+1)
    return (jit.load(cubin,"qa6_tma",(160,1,1),size),
            jit.load(cubin,"qa6_norm",(128,1,1),0))


def raw_tma(x, blob, uk):
    from sgl_nvidia_mega.common import jit
    out=x.new_empty((6,2048))
    jit.launch(kernels(uk)[0], (128,1,1), [jit.pointer(t) for t in (x,blob,out)],
               torch.cuda.current_stream().cuda_stream)
    return out


def pair_norm(raw, qw, kw, epsq=1e-6, epsk=1e-6):
    from sgl_nvidia_mega.common import jit
    q=raw.new_empty((6,1536))
    k=raw.new_empty((6,512))
    jit.launch(kernels(8)[1],(6,1,1),[jit.pointer(t) for t in (raw,qw,kw,q,k)]
               +[ctypes.c_float(epsq),ctypes.c_float(epsk)],torch.cuda.current_stream().cuda_stream)
    return q,k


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


def prepare_model(model, mode):
    """Build packed weight copies once, after checkpoint load and before capture."""
    import logging
    from sglang.srt.runtime_context import get_exec, get_parallel
    if mode not in ("norm", "4", "8", "16"):
        return
    if get_exec().deterministic.enable_deterministic_inference:
        return
    p = get_parallel()
    # Q-A and KV-A are replicated. The downstream Q-B projection is sharded.
    # Restrict wider groups to the paired RMSNorm on the original projection.
    if p.attn_dcp_size != 1:
        return
    if not (TP4_C1 and p.attn_tp_size == 4) and not (
        mode == "norm"
        and os.environ.get("SGLANG_OPT_DSA_WIDE_QA6") == "1"
        and ((TP8_C1 and p.attn_tp_size == 8) or (TP16_C1 and p.attn_tp_size == 16))
        and p.tp_size == p.attn_tp_size
    ):
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return
    count = 0
    for layer in getattr(getattr(model, "model", model), "layers", []):
        a = getattr(layer, "self_attn", None)
        if a is None or not getattr(a, "use_dsa", False):
            continue
        a._qa6_state = None
        if p.attn_tp_size != 4 and (
            getattr(a, "num_heads", None) != 64
            or getattr(a, "num_local_heads", None) != 64 // p.attn_tp_size
        ):
            continue
        if (
            getattr(a, "is_nextn", False)
            or not getattr(a, "dsa_decode_absorb_under_indexer", False)
            or getattr(a, "fused_a_gemm_backend", "auto") not in ("auto", "jit")
            or (a.q_lora_rank, a.kv_lora_rank, a.qk_rope_head_dim) != (1536, 512, 0)
            or a.rotary_emb is not None
        ):
            continue
        projection = getattr(a, "fused_qkv_a_proj_with_mqa", None)
        weight = getattr(projection, "weight", None)
        if (
            weight is None
            or weight.dtype != torch.bfloat16
            or weight.shape != (2048, 4096)
            or not weight.is_cuda
            or not weight.is_contiguous()
            or getattr(projection, "bias", None) is not None
            or getattr(projection, "set_lora", False)
            or not _norm_ok(a.q_a_layernorm, 1536, weight.device)
            or not _norm_ok(a.kv_a_layernorm, 512, weight.device)
        ):
            continue
        kernels(8)
        uk = 0 if mode == "norm" else int(mode)
        if uk:
            kernels(uk)
        a._qa6_state = (weight.data_ptr(), uk, pack(weight.detach(), uk) if uk else None)
        count += 1
    logging.getLogger(__name__).warning(
        "GLM SM103 verify projection mode %s prepared on %d target layers", mode, count
    )
