import ctypes as c,sys,struct,zlib,subprocess
from pathlib import Path
import numpy as np

C=r'''
#include <stdint.h>
#include <string.h>
#define PUT(val) do {unsigned q=(val); b|=(uint64_t)(q>>5)<<n;n+=q&31; \
 if(n>=32){uint32_t l=b;memcpy(p,&l,4);n-=32;p+=4;b>>=32;}}while(0)
uint64_t band(const uint8_t*x,uint8_t*out,const uint32_t*tab,int w,int lo,int hi,int last,unsigned filter,unsigned end){
 uint64_t b=0,a=1,d=0;
 uint8_t*p=out;
 int n=0;
 for(int y=lo;y<hi;y++){
  const uint8_t*r=x+y*w;
  const uint8_t*u=y?r-w:0;
  PUT(filter);
  a+=2;d+=a;
  for(int i=0;i<w;i+=2){
   unsigned l=(uint8_t)(r[i]-(u?u[i]:0));
   unsigned h=(uint8_t)(r[i+1]-(u?u[i+1]:0));
   PUT(tab[(l<<8)|h]);
   d+=2*a+2*l+h;
   a+=l+h;
  }
 }
 PUT(end);
 if(!last)n+=3;
 while(n>0){*p++=(uint8_t)b;b>>=8;n-=8;}
 if(!last){*p++=0;*p++=0;*p++=255;*p++=255;}
 return ((d%65521)<<48)|((a%65521)<<32)|(uint32_t)(p-out);
}
void b64_encode(const uint8_t*src,size_t n,uint8_t*dst){
 static const char T[65]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
 size_t i=0,j=0;
 for(;i+3<=n;i+=3,j+=4){
  uint32_t v=((uint32_t)src[i]<<16)|((uint32_t)src[i+1]<<8)|src[i+2];
  dst[j]=T[(v>>18)&63];dst[j+1]=T[(v>>12)&63];dst[j+2]=T[(v>>6)&63];dst[j+3]=T[v&63];
 }
 if(i<n){
  uint32_t v=(uint32_t)src[i]<<16;
  if(i+1<n)v|=(uint32_t)src[i+1]<<8;
  dst[j]=T[(v>>18)&63];dst[j+1]=T[(v>>12)&63];
  dst[j+2]=(i+1<n)?T[(v>>6)&63]:'=';
  dst[j+3]='=';
 }
}
'''
def codes(lens):
 out=[0]*len(lens)
 x=0
 for i in sorted(range(len(lens)),key=lens.__getitem__):
  k=lens[i]
  if k:
   rev=int(f'{x>>(15-k):0{k}b}'[::-1],2)
   out[i]=rev*32+k
   x+=1<<(15-k)
 assert x==1<<15
 return np.array(out,np.uint32)

L=[4 if x<4 else 6 if x<8 else 7 if x<16 else 8 if x<32 else 11 for x in (min(i,255-i) for i in range(256))]+[5]
H=[2 if i==11 else 3 if i in (1,4,5,6,7,8) else 0 for i in range(19)]
order=(16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15)
T=codes(L)
A,B=T[:256,None],T[None,:256]
TAB=((A>>5)|((B>>5)<<(A&31)))*32+((A&31)+(B&31))

def header(last):
 bits=(int(last)|4)|(15<<13)
 n=17
 for i in order:
  bits|=H[i]<<n
  n+=3
 t=codes(H)
 for i in L+[1]:
  val=int(t[i])
  bits|=(val>>5)<<n
  n+=val&31
 assert n==656
 return bits.to_bytes(n//8,'little')
HEAD=[header(False),header(True)]
def chunk(k,b):
 return struct.pack('>I4s',len(b),k),b,struct.pack('>I',zlib.crc32(b,zlib.crc32(k)))


def _stripe_bytes(img, start, stop):
    from PIL import Image
    size = (stop-start)*img.width*3
    encoder = Image._getencoder("RGB", "raw", "RGB")
    try:
        encoder.setimage(img.im, (0, start, img.width, stop))
        written, status, data = encoder.encode(size+1)
        if status != 1 or written != size or len(data) != size:
            raise ValueError("Pillow returned an incomplete RGB stripe")
        return data
    finally:
        encoder.cleanup()

def encode(img,pool,fn,rows=256,limit=None):
 w,h=img.size
 if img.mode!='RGB' or w%2 or w>4096 or h>4096 or min(w,h,rows)<1:
  raise ValueError('RGB image with even width up to 4096x4096 required')
 # 在线程池分发前完成加载，所有条带只读同一幅不可变图像。
 img.load()
 def band(lo):
  hi=min(lo+rows,h)
  # Up 过滤依赖前一行。只把 [lo, hi) 计入本次数据和校验和。
  start=max(0,lo-1)
  src=_stripe_bytes(img,start,hi)
  n=(hi-lo)*(3*w+1)
  last=hi==h
  hdr=HEAD[last]
  buf=np.empty(len(hdr)+(n*11+7)//8+8,np.uint8)
  buf[:len(hdr)]=np.frombuffer(hdr,np.uint8)
  r=fn(src,buf.ctypes.data+len(hdr),TAB.ctypes.data,3*w,lo-start,hi-start,last,int(T[2]),int(T[256]))
  return chunk(b'IDAT',memoryview(buf)[:len(hdr)+(r&0xffffffff)]),r>>32,n
 fields=struct.pack('>2I5B',w,h,8,2,0,0,0)
 out=[b'\x89PNG\r\n\x1a\n',*chunk(b'IHDR',fields),*chunk(b'IDAT',b'\x78\x01')]
 a,b=1,0
 for parts,ck,n in pool.map(band,range(0,h,rows)):
  b=(b+(ck>>16)+n*(a-1))%65521
  a=(a+(ck&65535)-1)%65521
  out.extend(parts)
 out.extend(chunk(b'IDAT',struct.pack('>I',(b<<16)|a)))
 out.extend(chunk(b'IEND',b''))
 if limit is not None and sum(map(len,out))>=limit:
  return None
 return b''.join(out)

import io
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps

LOG=logging.getLogger("uvicorn.error")
def encode_array(rgb_arr,pool,fn_ptr,rows=128,limit=None):
 h,w,ch=rgb_arr.shape
 if ch!=3 or rgb_arr.dtype!=np.uint8 or not rgb_arr.flags.c_contiguous or w%2 or w>4096 or h>4096 or min(w,h,rows)<1:
  return None
 base_ptr=rgb_arr.ctypes.data
 row_bytes=3*w
 def band(lo):
  hi=min(lo+rows,h)
  start=max(0,lo-1)
  src_ptr=c.c_void_p(base_ptr+start*row_bytes)
  n=(hi-lo)*(row_bytes+1)
  last=hi==h
  hdr=HEAD[last]
  buf=np.empty(len(hdr)+(n*11+7)//8+8,np.uint8)
  buf[:len(hdr)]=np.frombuffer(hdr,np.uint8)
  r=fn_ptr(src_ptr,buf.ctypes.data+len(hdr),TAB.ctypes.data,row_bytes,lo-start,hi-start,last,int(T[2]),int(T[256]))
  return chunk(b'IDAT',memoryview(buf)[:len(hdr)+(r&0xffffffff)]),r>>32,n
 fields=struct.pack('>2I5B',w,h,8,2,0,0,0)
 out=[b'\x89PNG\r\n\x1a\n',*chunk(b'IHDR',fields),*chunk(b'IDAT',b'\x78\x01')]
 a,b=1,0
 for parts,ck,n in pool.map(band,range(0,h,rows)):
  b=(b+(ck>>16)+n*(a-1))%65521
  a=(a+(ck&65535)-1)%65521
  out.extend(parts)
 out.extend(chunk(b'IDAT',struct.pack('>I',(b<<16)|a)))
 out.extend(chunk(b'IEND',b''))
 if limit is not None and sum(map(len,out))>=limit:
  return None
 return b''.join(out)

def load(path):
    if sys.byteorder!="little":
        raise ValueError("little endian required")
    lib=c.CDLL(str(path))
    fn=lib.band
    fn.argtypes=[c.c_char_p,c.c_void_p,c.c_void_p]+[c.c_int]*4+[c.c_uint]*2
    fn.restype=c.c_uint64
    return fn

def load_ptr(path):
    if sys.byteorder!="little":
        raise ValueError("little endian required")
    lib=c.CDLL(str(path))
    fn=lib.band
    fn.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p]+[c.c_int]*4+[c.c_uint]*2
    fn.restype=c.c_uint64
    return fn

def load_b64(path):
    if sys.byteorder!="little":
        raise ValueError("little endian required")
    lib=c.CDLL(str(path))
    fn=lib.b64_encode
    fn.argtypes=[c.c_void_p,c.c_size_t,c.c_void_p]
    fn.restype=None
    return fn

def encode_b64_parallel(data,pool,b64_fn,workers):
    import codecs
    src_arr=np.frombuffer(data,np.uint8)
    n=int(src_arr.size)
    if n==0:
        return ""
    out_len=((n+2)//3)*4
    out=np.empty(out_len,np.uint8)
    src_base=src_arr.ctypes.data
    dst_base=out.ctypes.data
    if n<65536 or workers<=1:
        b64_fn(c.c_void_p(src_base),n,c.c_void_p(dst_base))
        return codecs.ascii_decode(memoryview(out))[0]
    step=(((n+workers-1)//workers)+2)//3*3
    ranges=[(lo,min(lo+step,n)) for lo in range(0,n,step)]
    def work(rng):
        lo,hi=rng
        b64_fn(c.c_void_p(src_base+lo),hi-lo,c.c_void_p(dst_base+(lo//3)*4))
    list(pool.map(work,ranges))
    return codecs.ascii_decode(memoryview(out))[0]

def create_library(path):
    import base64
    from PIL import Image
    subprocess.run(["cc","-O3","-std=c99","-fPIC","-shared","-xc","-","-o",str(path)],
                   input=C,text=True,check=True,timeout=20)
    fn=load(path)
    b64_fn=load_b64(path)
    rgb=np.arange(65*256*3,dtype=np.uint8).reshape(65,256,3)
    rgb[1:]=rgb[1:]+np.arange(64,dtype=np.uint8)[:,None,None]*97
    im=Image.fromarray(rgb)
    with ThreadPoolExecutor(2) as pool:
        data=encode(im,pool,fn,rows=8)
        for sample in (b"",b"a",b"ab",b"abc",bytes(range(256)),data):
            got=encode_b64_parallel(sample,pool,b64_fn,4)
            want=base64.b64encode(sample).decode("ascii")
            if got!=want:
                raise ValueError(f"Base64 self-check failed len={len(sample)}")
    with Image.open(io.BytesIO(data)) as decoded:
        if decoded.mode!="RGB" or decoded.size!=im.size or decoded.tobytes()!=im.tobytes():
            raise ValueError("PNG self-check failed")

def attach_b64(original,png_encoder,prepare_fn,uncompressed_modes):
    if os.getenv("MINIMAX_H3_PNG_PAIRS","1")!="1":
        return original
    default_workers=min(16,os.cpu_count() or 8)
    workers=int(os.getenv("MINIMAX_H3_PNG_THREADS",str(default_workers)))
    if not 1<=workers<=32:
        raise ValueError("expected 1 to 32 PNG workers")
    so_path=Path(__file__).with_name("_minimax_pairs.so")
    b64_fn=load_b64(so_path)
    @lru_cache(maxsize=1)
    def get_pool(pid):
        return ThreadPoolExecutor(workers,thread_name_prefix="h3-b64")
    @wraps(original)
    def wrapped(image,format="png",output_compression=100):
        try:
            if format=="png" and max(0,min(9,9-output_compression//11))==0:
                prepared=prepare_fn(image,format)
                if prepared.mode in uncompressed_modes:
                    mv=png_encoder(prepared)
                    return encode_b64_parallel(mv,get_pool(os.getpid()),b64_fn,workers)
        except Exception as exc:
            LOG.warning("MiniMax parallel base64 failed, using official encoder %s",exc)
        return original(image,format=format,output_compression=output_compression)
    return wrapped

def attach(original):
    if os.getenv("MINIMAX_H3_PNG_PAIRS","1")!="1":
        return original
    default_workers=min(16,os.cpu_count() or 8)
    workers=int(os.getenv("MINIMAX_H3_PNG_THREADS",str(default_workers)))
    if not 1<=workers<=32:
        raise ValueError("expected 1 to 32 PNG workers")
    stripe_rows=128 if workers>=12 else 256
    so_path=Path(__file__).with_name("_minimax_pairs.so")
    fn=load(so_path)
    fn_ptr=load_ptr(so_path)
    @lru_cache(maxsize=1)
    def get_pool(pid):
        return ThreadPoolExecutor(workers,thread_name_prefix="h3-png")
    @wraps(original)
    def wrapped(image):
        try:
            if (image.mode=="RGB" and image.size==(4096,4096)
                    and not any(k in image.info for k in ("transparency","icc_profile","exif"))):
                arr=getattr(image,"_minimax_rgb_array",None)
                data=None
                if isinstance(arr,np.ndarray) and arr.shape==(4096,4096,3):
                    data=encode_array(arr,get_pool(os.getpid()),fn_ptr,rows=stripe_rows,limit=4096*4096*3)
                if data is None:
                    data=encode(image,get_pool(os.getpid()),fn,rows=stripe_rows,limit=4096*4096*3)
                if data is not None:
                    LOG.info("MiniMax PNG pairs bytes=%d workers=%d stripe_rows=%d direct=%d",
                             len(data),workers,stripe_rows,int(isinstance(arr,np.ndarray)))
                    return memoryview(data)
                LOG.info("MiniMax PNG pairs size limit, using official encoder")
        except Exception as exc:
            LOG.warning("MiniMax PNG pairs failed, using official encoder %s",exc)
        return original(image)
    return wrapped
