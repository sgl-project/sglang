# SPDX-License-Identifier: Apache-2.0
"""TP4 draft decode on SM103. Two launches across one to four requests.

Weights are prepacked once in the MMA A-fragment order. RMS norms use the
serving decode reduction tree. Both projections round at the BF16 boundaries
before writing raw FP8 cache and query bytes. The split-K order differs from
the scalar GEMV implementation and requires a native acceptance check.
"""

import ctypes
from functools import lru_cache

import torch

SOURCE = r"""
using u16 = unsigned short;
using u32 = unsigned int;
using u8 = unsigned char;

__device__ __forceinline__ u32 addr(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void wait_input() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void start_next() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void prefetch(u8* sm, const u8* weights, u32 bars) {
    // 128 KiB of immutable weights per CTA, both kernels. No ring wrap.
    if (threadIdx.x == 0) {
        #pragma unroll
        for(int i=0;i<8;++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(bars+8*i):"memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        #pragma unroll
        for(int i=0;i<8;++i) {
            const int off=i*16384;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],16384;"
                         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%1],[%2],16384,[%0];"
                         ::"r"(bars+i*8),"r"(addr(sm)+off),
                           "l"(weights+blockIdx.x*131072+off):"memory");
        }
    }
}
__device__ __forceinline__ void wait_tile(u32 bar){
    u32 done;
    do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0;"
                     "selp.u32 %0,1,0,p;}" : "=r"(done) : "r"(bar) : "memory");
    } while (!done);
}
__device__ __forceinline__ float fp(u16 a) {return __uint_as_float((u32)a<<16);}
__device__ __forceinline__ u16 bf(float a) {
    u16 x;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(x) : "f"(a));
    return x;
}
__device__ __forceinline__ u16 e4pair(u16 a, u16 b) {
    u16 x;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(x) : "f"(fp(b)),"f"(fp(a)));
    return x;
}
__device__ __forceinline__ void combine(float4& a, float4 b) {
    a.x+=b.x; a.y+=b.y; a.z+=b.z; a.w+=b.w;
}
__device__ __forceinline__ uint4 a_frag(u32 p) {
    uint4 a;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];":
                 "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(p));
    return a;
}
__device__ __forceinline__ uint2 b_frag(u32 p) {
    uint2 b;
    asm volatile("ld.shared.u32 %0,[%2]; ld.shared.u32 %1,[%2+16];":
                 "=&r"(b.x),"=r"(b.y):"r"(p));
    return b;
}
__device__ __forceinline__ void mma(float4& d, uint4 a, uint2 b){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 :"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
                 :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}

// Rows are processed in pairs by two 128-thread groups. For Q/KV the
// fourth warp of each group instead normalizes KV independently.
template<int V>
struct Vec {
    union { uint4 v[2*V]; u16 x[16*V]; };
    __device__ __forceinline__ void load(const u16* p) {
        #pragma unroll
        for(int i=0;i<2*V;i++)
            v[i]=*reinterpret_cast<const uint4*>(p+(i/2)*2048+(i&1)*8);
    }
    __device__ __forceinline__ void store(u16* p) {
        #pragma unroll
        for(int i=0;i<2*V;i++)
            *reinterpret_cast<uint4*>(p+(i/2)*2048+(i&1)*8)=v[i];
    }
    __device__ __forceinline__ float sumsq() {
        float a=0, b=0;
        #pragma unroll
        for(int i=0;i<16*V;i+=2) {
            float r=fp(x[i]), s=fp(x[i+1]);
            a=fmaf(r,r,a); b=fmaf(s,s,b);
        }
        float out=a+b;
        #pragma unroll
        for(int i=16;i>0;i>>=1) out+=__shfl_xor_sync(0xffffffffu,out,i);
        return out;
    }
    __device__ __forceinline__ void norm(const Vec& g, float inv) {
        #pragma unroll
        for(int i=0;i<16*V;i++) x[i]=bf((fp(x[i])*fp(g.x[i]))*inv);
    }
};
constexpr int W=131072, XP=8208, QP=3088, BAR=W+4096;
constexpr int XBASE=BAR+128, BN=XBASE+4*QP;

extern "C" __global__ __launch_bounds__(256,1)
void draft_a(const u16* x, const u16* gain, const u8* packed,
             u16* out, float eps, int m, int apply_norm) {
    extern __shared__ __align__(128) u8 sm[];
    int t=threadIdx.x, w=t/32, l=t%32, pair=t/128, off=(t%128)*16;
    float4* partial=reinterpret_cast<float4*>(sm+W);
    float* tmp=reinterpret_cast<float*>(partial);
    u32 base=addr(sm), bars=base+BAR;
    prefetch(sm,packed,bars);
    Vec<2> g;
    g.load(gain+off);
    start_next();
    wait_input();
    for(int i=0;i<m;i+=2) {
        int row=i+pair;
        Vec<2> a;
        if (row<m) a.load(x+row*4096+off);
        if (apply_norm) {
            if(row<m) {
                float s=a.sumsq();
                if(!l) tmp[w]=s;
            }
            __syncthreads();
            if(row<m) {
                float* r=tmp+pair*4;
                a.norm(g,rsqrtf((((r[0]+r[1])+r[2])+r[3])*(1.f/4096.f)+eps));
            }
        }
        if(row<m) a.store(reinterpret_cast<u16*>(sm+XBASE+row*XP)+off);
        __syncthreads();
    }
    // Each warp owns a K=512 stripe. The extra MMA columns alias row 0.
    const u32 xp=base+XBASE+((l>>2)<m?(l>>2):0)*XP+w*1024+(l&3)*4;
    float4 d=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<8;++j) {
        wait_tile(bars+8*j);
        uint4 a[4]; uint2 b[4];
        #pragma unroll
        for(int u=0;u<4;++u) {
            a[u]=a_frag(base+j*16384+((w*4+u)*32+l)*16);
            b[u]=b_frag(xp+(4*j+u)*32);
        }
        #pragma unroll
        for(int u=0;u<4;++u) mma(d,a[u],b[u]);
    }
    partial[t]=d;
    __syncthreads();
    if(w==0) {
        #pragma unroll
        for(int i=1;i<8;++i) combine(d,partial[i*32+l]);
        const int r=(l&3)*2, col=blockIdx.x*16+(l>>2);
        if(r<m) {
            out[r*2048+col]=bf(d.x);
            out[r*2048+col+8]=bf(d.z);
        }
        if(r+1<m) {
            out[(r+1)*2048+col]=bf(d.y);
            out[(r+1)*2048+col+8]=bf(d.w);
        }
    }
}

extern "C" __global__ __launch_bounds__(256,1)
void draft_b(const u16* x, const u16* qgain, const u16* kgain, const u8* packed,
             u16* qnope, u16* kn, u8* qout, u8* kv, const long long* loc,
             float epsq, float epsk, int m, int loc32) {
    extern __shared__ __align__(128) u8 sm[];
    int t=threadIdx.x, w=t/32, l=t%32, pair=t/128, off=(t%128)*16;
    int h=blockIdx.x/8;
    u32 rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));
    float4* partial=reinterpret_cast<float4*>(sm+W);
    float* tmp=reinterpret_cast<float*>(partial);
    u32 base=addr(sm), bars=base+BAR;
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    prefetch(sm,packed,bars);
    const bool is_kv=(w&3)==3;
    Vec<1> g;
    if (!is_kv) g.load(qgain+off);
    else if (!blockIdx.x) g.load(kgain+l*16);
#if EARLY_B
    start_next();
#endif
    wait_input();
    for(int i=0;i<m;i+=2) {
        int row=i+pair;
        Vec<1> a;
        if (row<m && !is_kv) {
            a.load(x+row*2048+off);
            float s=a.sumsq();
            if(!l) tmp[w]=s;
        }
        __syncthreads();
        if(row<m && !is_kv) {
            float* r=tmp+pair*4;
            a.norm(g,rsqrtf(((r[0]+r[1])+r[2])*(1.f/1536.f)+epsq));
            a.store(reinterpret_cast<u16*>(sm+XBASE+row*QP)+off);
        } else if(row<m && !blockIdx.x) {
            a.load(x+row*2048+off);
            a.norm(g,rsqrtf(a.sumsq()*(1.f/512.f)+epsk));
            a.store(kn+row*512+l*16);
            long long slot=loc32?((const int*)loc)[row]:loc[row];
            if(slot!=0) {
                union { u16 v[8]; uint4 u; } bytes;
                #pragma unroll
                for(int j=0;j<8;j++) bytes.v[j]=e4pair(a.x[2*j],a.x[2*j+1]);
                *reinterpret_cast<uint4*>(kv+slot*512+l*16)=bytes.u;
            }
        }
        __syncthreads();
    }
    // Phase 1 has two 16-column MMA tiles, each split across four warps.
    const int mt=w%2, kt=w/2;
    const u32 qp=base+XBASE+((l>>2)<m?(l>>2):0)*QP+(l&3)*4;
    float4 d=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<6;++j) {
        wait_tile(bars+8*j);
        uint4 a[4]; uint2 b[4];
        #pragma unroll
        for(int u=0;u<4;++u) {
            int s=16*j+kt+4*u;
            a[u]=a_frag(base+((s*2+mt)*32+l)*16);
            b[u]=b_frag(qp+s*32);
        }
        #pragma unroll
        for(int u=0;u<4;++u) mma(d,a[u],b[u]);
    }
    partial[t]=d;
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if(kt==0) {
        #pragma unroll
        for(int j=1;j<4;++j) combine(d,partial[t+64*j]);
        const int g=l/4, tq=l%4, col=rank*32+mt*16+g;
        u32 y[4]={bf(d.x),bf(d.y),bf(d.z),bf(d.w)};
        #pragma unroll
        for(int i=0;i<2;i++) {
            int row=tq*2+i;
            if(row<m) {
                qnope[(row*16+h)*256+col]=y[i];
                qnope[(row*16+h)*256+col+8]=y[i+2];
            }
            // Pair adjacent K values. Broadcast each packed fragment to
            // eight SMs, distributing the exchanges between both lanes.
            u32 lo=y[i], hi=y[i+2];
            u32 lo2=__shfl_xor_sync(0xffffffffu,lo,4);
            u32 hi2=__shfl_xor_sync(0xffffffffu,hi,4);
            u32 v0=(g&1)?lo2|(lo<<16):lo|(lo2<<16);
            u32 v1=(g&1)?hi2|(hi<<16):hi|(hi2<<16);
            u32 off=base+BN+((rank*2+mt)*32+row*4+g/2)*8;
            #pragma unroll
            for(int j=0;j<4;j++) {
                u32 dst;
                asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(dst):"r"(off),"r"(4*(g&1)+j));
                asm volatile("st.shared::cluster.v2.u32 [%0],{%1,%2};"::"r"(dst),"r"(v0),"r"(v1):"memory");
            }
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // Phase 2 consumes the BF16 intermediate from every CTA in the cluster.
    const int nt=w%4, kt2=w/4;
    float4 c=make_float4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<2;++j) {
        wait_tile(bars+8*(6+j));
        uint4 a[4]; uint2 b[4];
        #pragma unroll
        for(int u=0;u<4;++u) {
            int s=8*j+kt2+2*u;
            a[u]=a_frag(base+98304+((s*4+nt)*32+l)*16);
            b[u]=*reinterpret_cast<uint2*>(sm+BN+(s*32+l)*8);
        }
        #pragma unroll
        for(int u=0;u<4;++u) mma(c,a[u],b[u]);
    }
    partial[t]=c;
    __syncthreads();
    if(kt2==0) {
        combine(c,partial[t+128]);
        const int col=rank*64+nt*16+l/4, row=2*(l%4);
        if(row<m) {
            u8* out=qout+(row*16+h)*512+col;
            out[0]=(u8)e4pair(bf(c.x),0);
            out[8]=(u8)e4pair(bf(c.z),0);
        }
        if(row+1<m) {
            u8* out=qout+((row+1)*16+h)*512+col;
            out[0]=(u8)e4pair(bf(c.y),0);
            out[8]=(u8)e4pair(bf(c.w),0);
        }
    }
#if !EARLY_B
    start_next();
#endif
}
"""


@lru_cache(None)
def kernels(early_b):
    from sgl_nvidia_mega.common import jit

    settings = ("-std=c++17", f"-DEARLY_B={int(early_b)}")
    cubin = jit.compile_source(SOURCE, f"h143_mma_{int(early_b)}", "sm_103a", settings)
    xbase = 131072 + 4096 + 128
    return (
        jit.load(cubin, "draft_a", (256, 1, 1), xbase + 4 * 8208),
        jit.load(cubin, "draft_b", (256, 1, 1), xbase + 4 * 3088 + 4096),
    )


def pack_a(w):
    """A lane owns one uint4, in the order required by mma.m16n8k16."""
    assert w.shape == (2048, 4096)
    return (
        w.reshape(128, 2, 8, 8, 8, 4, 2, 4, 2)
        .permute(0, 4, 3, 5, 2, 7, 6, 1, 8)
        .contiguous()
    )


def pack_b(q, k):
    """Pack [head, cta, K-step, N-tile, lane, A-register, pair]."""
    assert q.shape == (4096, 1536) and k.shape == (16, 256, 512)

    def phase(w, nt, steps):
        return (
            w.reshape(128, nt, 2, 8, steps, 2, 4, 2)
            .permute(0, 4, 1, 3, 6, 5, 2, 7)
            .reshape(128, -1)
        )

    return torch.cat([phase(q, 2, 96), phase(k.transpose(1, 2), 4, 16)], dim=1)


class Front:
    def __init__(self, gain, wa, gq, gk, wq, wk, eps, epsq, epsk, early_b=False):
        self.ka, self.kb = kernels(early_b)
        self.gain, self.wa = gain.contiguous(), pack_a(wa)
        self.qgain, self.kgain = gq.contiguous(), gk.contiguous()
        self.wb = pack_b(wq, wk)
        self.eps, self.epsq, self.epsk = map(ctypes.c_float, (eps, epsq, epsk))
        self.lat = wa.new_empty((4, 2048))

    def front_a(self, x, donorm):
        from sgl_nvidia_mega.common import jit

        m = x.shape[0]
        assert 1 <= m <= 4 and x.shape == (m, 4096) and x.dtype == torch.bfloat16
        assert x.is_contiguous() and not (x.data_ptr() % 16)
        args = [jit.pointer(t) for t in (x, self.gain, self.wa, self.lat)]
        args += [self.eps, ctypes.c_int(m), ctypes.c_int(int(donorm))]
        jit.launch(self.ka, (128, 1, 1), args, torch.cuda.current_stream().cuda_stream)
        return self.lat[:m]

    def qprep(self, qout, kv, loc, qnope, kn):
        from sgl_nvidia_mega.common import jit

        m = loc.numel()
        assert 1 <= m <= 4 and loc.dtype in (torch.int32, torch.int64)
        args = [
            jit.pointer(t)
            for t in (
                self.lat,
                self.qgain,
                self.kgain,
                self.wb,
                qnope,
                kn,
                qout,
                kv,
                loc,
            )
        ]
        args += [
            self.epsq,
            self.epsk,
            ctypes.c_int(m),
            ctypes.c_int(loc.dtype == torch.int32),
        ]
        jit.launch(
            self.kb,
            (128, 1, 1),
            args,
            torch.cuda.current_stream().cuda_stream,
            cluster=(8, 1, 1),
        )
