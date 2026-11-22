// Quantize-on-gather: builds the padded GEMM A operand (dense rows, im2col, transposed-conv rows or sparse
// gather) and packs it to NVFP4 in one pass, instead of writing an FP32 operand and packing it separately
// (fast_lowering.py). Same per-block arithmetic as pack_two_level in nvfp4_packed.cu, so the packed values
// and E4M3 scales are byte-identical to the unfused path; only the FP32 operand round trip is removed.
#define main bmq_upstream_example_main
#include "79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
#undef main

using BmqGatherConfig=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

enum GatherMode { kDense=0, kConv=1, kDeconv=2, kSparse=3 };

struct GatherParams {
  int mode, rows, k;            // valid operand rows and columns (K before padding)
  int n, c, h, w;               // conv/deconv input NCHW; sparse: c = channels, n = feature rows
  int kh, kw, sh, sw, ph, pw, dh, dw, hout, wout, volume;
};

// Element (row, column) of the unpadded operand; zero outside it (row/column padding).
__device__ __forceinline__ float fetch(const float* x,const long* table,const GatherParams& p,int row,int col) {
  if(row>=p.rows||col>=p.k) return 0.f;
  switch(p.mode) {
    case kDense: return x[(long)row*p.k+col];
    case kConv: {
      int b=row/(p.hout*p.wout), ho=(row/p.wout)%p.hout, wo=row%p.wout;
      int ch=col/(p.kh*p.kw), i=(col/p.kw)%p.kh, j=col%p.kw;
      int y=ho*p.sh-p.ph+i*p.dh, xx=wo*p.sw-p.pw+j*p.dw;
      if(y<0||y>=p.h||xx<0||xx>=p.w) return 0.f;
      return x[(((long)b*p.c+ch)*p.h+y)*p.w+xx];
    }
    case kDeconv: {
      int b=row/(p.h*p.w), y=(row/p.w)%p.h, xx=row%p.w;
      return x[(((long)b*p.c+col)*p.h+y)*p.w+xx];
    }
    default: {  // sparse: offset-major then channel; index == feature rows is the zero row
      long source=table[(long)row*p.volume+col/p.c];
      return source==p.n ? 0.f : x[source*p.c+col%p.c];
    }
  }
}

template<class Element,class Scale,class SFLayout>
__global__ void gather_pack(const float* x,const long* table,GatherParams p,Element* packed,Scale* scales,
                            int rows,int columns,float global,SFLayout layout) {
  int block=blockIdx.x*blockDim.x+threadIdx.x;
  if(block>=rows*(columns/16)) return;
  int row=block/(columns/16), column=(block%(columns/16))*16;
  float v[16];
  float maximum=0.f;
  for(int j=0;j<16;++j) { v[j]=fetch(x,table,p,row,column+j); maximum=fmaxf(maximum,fabsf(v[j])); }
  float desired=fmaxf(1.f/512.f,fminf(maximum/(6.f*global),448.f));
  Scale sf(desired);
  scales[layout(row,column,0)]=sf;
  float scale=float(sf)*global;
  auto values=cute::subbyte_iterator<Element>(packed);
  for(int j=0;j<16;++j) values[row*columns+column+j]=Element(fmaxf(-6.f,fminf(6.f,v[j]/scale)));
}

size_t bmq_gather_scale_bytes(int m,int n,int k) {
  return cute::cosize(BmqGatherConfig::tile_atom_to_shape_SFA(cute::make_shape(m,n,k,1)));
}

int bmq_gather_pack(const float* x,const long* table,GatherParams p,void* packed,void* scales,int m,int n,int k,
                    float global,cudaStream_t stream) {
  int blocks=(m*(k/16)+127)/128;
  gather_pack<<<blocks,128,0,stream>>>(x,table,p,static_cast<ElementA::DataType*>(packed),
      static_cast<ElementA::ScaleFactorType*>(scales),m,k,global,
      BmqGatherConfig::tile_atom_to_shape_SFA(cute::make_shape(m,n,k,1)));
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

// ---- F2 (2026-11-19): same values and scales, cheaper memory traffic -------------------------------------------
// F1's kernel writes each 4-bit value through cute's sub-byte reference (an atomicCAS loop per value, 16 per thread)
// and maps neighbouring threads to neighbouring 16-column blocks, so im2col reads are strided by h*w. Here each
// thread assembles its 8 packed bytes in a register and stores them once; conv/deconv threads run row-fastest
// (neighbouring output pixels -> neighbouring input addresses); dense and channel-aligned sparse rows use float4 loads.
__device__ __forceinline__ void load16(const float* x,const long* table,const GatherParams& p,int row,int col,float* v) {
  if(row<p.rows&&col+16<=p.k) {
    const float* src=nullptr;
    if(p.mode==kDense&&(p.k&3)==0) src=x+(long)row*p.k+col;
    else if(p.mode==kSparse&&p.c%16==0) {
      long source=table[(long)row*p.volume+col/p.c];
      if(source==p.n) { for(int j=0;j<16;++j) v[j]=0.f; return; }
      src=x+source*p.c+col%p.c;
    }
    if(src) {
      const float4* s4=reinterpret_cast<const float4*>(src);
      for(int q=0;q<4;++q) { float4 f=__ldg(s4+q); v[4*q]=f.x; v[4*q+1]=f.y; v[4*q+2]=f.z; v[4*q+3]=f.w; }
      return;
    }
    if(p.mode==kConv) {
      int b=row/(p.hout*p.wout), ho=(row/p.wout)%p.hout, wo=row%p.wout, area=p.kh*p.kw;
      int ch=col/area, i=(col%area)/p.kw, j=col%p.kw;
      const float* plane=x+((long)b*p.c+ch)*p.h*p.w;
      for(int e=0;e<16;++e) {
        int y=ho*p.sh-p.ph+i*p.dh, xx=wo*p.sw-p.pw+j*p.dw;
        v[e]=(y<0||y>=p.h||xx<0||xx>=p.w) ? 0.f : __ldg(plane+(long)y*p.w+xx);
        if(++j==p.kw) { j=0; if(++i==p.kh) { i=0; plane+=(long)p.h*p.w; } }
      }
      return;
    }
    if(p.mode==kDeconv) {
      int b=row/(p.h*p.w), pixel=row%(p.h*p.w);
      const float* base=x+((long)b*p.c+col)*p.h*p.w+pixel;
      for(int e=0;e<16;++e) v[e]=__ldg(base+(long)e*p.h*p.w);
      return;
    }
  }
  for(int e=0;e<16;++e) v[e]=fetch(x,table,p,row,col+e);  // padding edges and unaligned shapes
}

template<class Element,class Scale,class SFLayout>
__global__ void gather_pack_fast(const float* x,const long* table,GatherParams p,uint8_t* packed,Scale* scales,
                                 int rows,int columns,float global,SFLayout layout,bool row_fast) {
  long index=(long)blockIdx.x*blockDim.x+threadIdx.x;
  int blocks=columns/16;
  if(index>=(long)rows*blocks) return;
  int row=row_fast ? int(index%rows) : int(index/blocks);
  int column=16*(row_fast ? int(index/rows) : int(index%blocks));
  float v[16];
  load16(x,table,p,row,column,v);
  float maximum=0.f;
  for(int j=0;j<16;++j) maximum=fmaxf(maximum,fabsf(v[j]));
  float desired=fmaxf(1.f/512.f,fminf(maximum/(6.f*global),448.f));  // pack_two_level's arithmetic, unchanged
  Scale sf(desired);
  scales[layout(row,column,0)]=sf;
  float scale=float(sf)*global;
  unsigned long long bits=0;
  for(int j=0;j<16;++j)
    bits|=(unsigned long long)(Element(fmaxf(-6.f,fminf(6.f,v[j]/scale))).raw()&0xF)<<(4*j);  // value j -> nibble j
  *reinterpret_cast<unsigned long long*>(packed+((long)row*columns+column)/2)=bits;
}

int bmq_gather_pack_fast(const float* x,const long* table,GatherParams p,void* packed,void* scales,int m,int n,int k,
                         float global,cudaStream_t stream) {
  long threads=(long)m*(k/16);
  bool row_fast=p.mode==kConv||p.mode==kDeconv;
  gather_pack_fast<ElementA::DataType><<<int((threads+255)/256),256,0,stream>>>(x,table,p,static_cast<uint8_t*>(packed),
      static_cast<ElementA::ScaleFactorType*>(scales),m,k,global,
      BmqGatherConfig::tile_atom_to_shape_SFA(cute::make_shape(m,n,k,1)),row_fast);
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ---- F3 (2026-11-20): hardware FP4 conversion, coalesced conv/deconv stores, fused GEMM epilogue ---------------
// cutlass::float_e2m1_t(float) rounds in software; cvt.rn.satfinite.e2m1x2.f32 does two values per instruction.
// bmq_selftest_cvt compares the two on all 2^32 inputs (after the packer's clamp) before F3 may be used.
__device__ __forceinline__ unsigned cvt_pair(float lo,float hi) {  // lo -> low nibble, hi -> high nibble
  unsigned out;
  asm("{\n.reg .b8 b0, b1, b2, b3;\ncvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\nmov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(out) : "f"(lo), "f"(hi));
  return out&0xFF;
}

__global__ void selftest_cvt(unsigned long long* mismatches,unsigned* first,unsigned* ran) {
  unsigned bits=blockIdx.x*blockDim.x+threadIdx.x;
  if(threadIdx.x==0) atomicAdd(ran,1u);  // positive control: every block must have run
  float x=fmaxf(-6.f,fminf(6.f,__uint_as_float(bits)));  // the packer clamps before converting
  unsigned soft=cutlass::float_e2m1_t(x).raw()&0xF, hard=cvt_pair(x,0.f)&0xF;
  if(soft!=hard) { if(atomicAdd(mismatches,1ull)==0) *first=bits; }
}

unsigned long long bmq_selftest_cvt(unsigned* first) {  // ~0 when the test did not run completely
  unsigned long long* count; unsigned* where; unsigned* ran;
  cudaMalloc(&count,sizeof(*count)); cudaMalloc(&where,sizeof(*where)); cudaMalloc(&ran,sizeof(*ran));
  cudaMemset(count,0,sizeof(*count)); cudaMemset(where,0,sizeof(*where)); cudaMemset(ran,0,sizeof(*ran));
  selftest_cvt<<<(1u<<24),256>>>(count,where,ran);  // 2^24 x 256 = every 32-bit pattern
  unsigned long long host=~0ull; unsigned blocks=0;
  if(cudaGetLastError()==cudaSuccess&&cudaDeviceSynchronize()==cudaSuccess) {
    cudaMemcpy(&host,count,sizeof(host),cudaMemcpyDeviceToHost);
    cudaMemcpy(first,where,sizeof(*first),cudaMemcpyDeviceToHost);
    cudaMemcpy(&blocks,ran,sizeof(blocks),cudaMemcpyDeviceToHost);
  }
  cudaFree(count); cudaFree(where); cudaFree(ran);
  return blocks==(1u<<24) ? host : ~0ull;
}

template<class Scale,class SFLayout>
__device__ __forceinline__ unsigned long long quantize16(const float* v,float global,Scale* scales,SFLayout layout,
                                                         int row,int column) {
  float maximum=0.f;
  for(int j=0;j<16;++j) maximum=fmaxf(maximum,fabsf(v[j]));
  float desired=fmaxf(1.f/512.f,fminf(maximum/(6.f*global),448.f));  // pack_two_level's arithmetic, unchanged
  Scale sf(desired);
  scales[layout(row,column,0)]=sf;
  float scale=float(sf)*global;
  unsigned long long bits=0;
  for(int j=0;j<16;j+=2)
    bits|=(unsigned long long)cvt_pair(fmaxf(-6.f,fminf(6.f,v[j]/scale)),fmaxf(-6.f,fminf(6.f,v[j+1]/scale)))<<(4*j);
  return bits;
}

// One CTA = 32 rows x 8 column blocks. Conv/deconv load row-fastest (coalesced input) and transpose through shared
// memory so each warp stores 4 rows x 64 contiguous bytes; dense/sparse load and store row-major directly.
template<class Scale,class SFLayout>
__global__ void __launch_bounds__(256) gather_pack_tiled(const float* x,const long* table,GatherParams p,uint8_t* packed,
    Scale* scales,int rows,int columns,float global,SFLayout layout,bool row_fast) {
  __shared__ unsigned long long tile[8][33];
  int blocks=columns/16, row0=blockIdx.x*32, cb0=blockIdx.y*8;
  int r=row_fast ? threadIdx.x&31 : threadIdx.x>>3, cb=row_fast ? threadIdx.x>>5 : threadIdx.x&7;
  int row=row0+r, block=cb0+cb;
  unsigned long long bits=0;
  if(row<rows&&block<blocks) {
    float v[16];
    load16(x,table,p,row,16*block,v);
    bits=quantize16(v,global,scales,layout,row,16*block);
  }
  if(row_fast) {
    tile[cb][r]=bits;
    __syncthreads();
    r=threadIdx.x>>3; cb=threadIdx.x&7; row=row0+r; block=cb0+cb;
    bits=tile[cb][r];
  }
  if(row<rows&&block<blocks) *reinterpret_cast<unsigned long long*>(packed+((long)row*columns+16*block)/2)=bits;
}

int bmq_gather_pack_tiled(const float* x,const long* table,GatherParams p,void* packed,void* scales,int m,int n,int k,
                          float global,cudaStream_t stream) {
  dim3 grid((m+31)/32,(k/16+7)/8);
  gather_pack_tiled<<<grid,256,0,stream>>>(x,table,p,static_cast<uint8_t*>(packed),
      static_cast<ElementA::ScaleFactorType*>(scales),m,k,global,
      BmqGatherConfig::tile_atom_to_shape_SFA(cute::make_shape(m,n,k,1)),p.mode==kConv||p.mode==kDeconv);
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

// Fused epilogue: GEMM output (BF16 for FP4, FP16 for FP16*) -> FP32 + per-column bias, written in the layout the
// next module reads. Same operations as `output[:rows, :n].float() + bias` and the permute/contiguous that follows.
__device__ __forceinline__ float widen(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float widen(__half v) { return __half2float(v); }

template<class T>
__global__ void epilogue_rows(const T* raw,long ld,const float* bias,int rows,int n,float* y) {
  long i=(long)blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=(long)rows*n) return;
  int r=int(i/n), c=int(i%n);
  float v=widen(raw[r*ld+c]);
  y[i]=bias ? __fadd_rn(v,bias[c]) : v;
}

template<class T>  // y[b, c, pixel] from raw[b*pixels + pixel, c], through a 32x32 shared tile
__global__ void epilogue_conv(const T* raw,long ld,const float* bias,int pixels,int n,float* y) {
  __shared__ float tile[32][33];
  int b=blockIdx.z, p0=blockIdx.x*32, c0=blockIdx.y*32;
  for(int k=threadIdx.y;k<32;k+=8) {
    int p=p0+k, c=c0+threadIdx.x;
    if(p<pixels&&c<n) { float v=widen(raw[((long)b*pixels+p)*ld+c]); tile[k][threadIdx.x]=bias ? __fadd_rn(v,bias[c]) : v; }
  }
  __syncthreads();
  for(int k=threadIdx.y;k<32;k+=8) {
    int c=c0+k, p=p0+threadIdx.x;
    if(p<pixels&&c<n) y[((long)b*n+c)*pixels+p]=tile[threadIdx.x][k];
  }
}

template<class T>  // y[b, c, y*kh+i, x*kw+j] from raw[(b*h+y)*w+x, (c*kh+i)*kw+j]; GEMM bias per column, module bias per c
__global__ void epilogue_deconv(const T* raw,long ld,const float* bias,const float* bias2,int nb,int cout,int h,int w,
                                int kh,int kw,float* y) {
  long i=(long)blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=(long)nb*cout*h*kh*w*kw) return;
  int X=int(i%(w*kw)); long t=i/(w*kw); int Y=int(t%(h*kh)); t/=h*kh; int c=int(t%cout), b=int(t/cout);
  int col=(c*kh+Y%kh)*kw+X%kw;
  float v=widen(raw[((long)(b*h+Y/kh)*w+X/kw)*ld+col]);
  if(bias) v=__fadd_rn(v,bias[col]);
  y[i]=bias2 ? __fadd_rn(v,bias2[c]) : v;
}

template<class T>
int bmq_epilogue_t(const void* raw,long ld,const float* bias,const float* bias2,int mode,int rows,int n,int nb,int h,
                   int w,int kh,int kw,float* y,cudaStream_t stream) {
  const T* in=static_cast<const T*>(raw);
  if(mode==0) epilogue_rows<<<int(((long)rows*n+255)/256),256,0,stream>>>(in,ld,bias,rows,n,y);
  else if(mode==1) { int pixels=h*w; dim3 grid((pixels+31)/32,(n+31)/32,nb);
                     epilogue_conv<<<grid,dim3(32,8),0,stream>>>(in,ld,bias,pixels,n,y); }
  else { long total=(long)nb*(n/(kh*kw))*h*kh*w*kw;
         epilogue_deconv<<<int((total+255)/256),256,0,stream>>>(in,ld,bias,bias2,nb,n/(kh*kw),h,w,kh,kw,y); }
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

int bmq_epilogue(const void* raw,bool bf16,long ld,const float* bias,const float* bias2,int mode,int rows,int n,int nb,
                 int h,int w,int kh,int kw,float* y,cudaStream_t stream) {
  return bf16 ? bmq_epilogue_t<__nv_bfloat16>(raw,ld,bias,bias2,mode,rows,n,nb,h,w,kh,kw,y,stream)
              : bmq_epilogue_t<__half>(raw,ld,bias,bias2,mode,rows,n,nb,h,w,kh,kw,y,stream);
}

// FP16* counterpart of the F3 packer (fairness: the matched baseline gets a one-pass gather too). Builds the padded
// FP16 [m, k_padded] operand from FP32 input; __float2half_rn is the rounding of torch's x.half(), and casting
// commutes with im2col/gather/zero padding, so the operand equals fast_lowering's. Same tiling as gather_pack_tiled.
__global__ void __launch_bounds__(256) gather_half(const float* x,const long* table,GatherParams p,__half* out,
                                                   int rows,int columns,bool row_fast) {
  __shared__ uint4 tile[8][32][2];
  int blocks=columns/16, row0=blockIdx.x*32, cb0=blockIdx.y*8;
  int r=row_fast ? threadIdx.x&31 : threadIdx.x>>3, cb=row_fast ? threadIdx.x>>5 : threadIdx.x&7;
  int row=row0+r, block=cb0+cb;
  uint4 half16[2]={};
  if(row<rows&&block<blocks) {
    float v[16];
    load16(x,table,p,row,16*block,v);
    __half* h=reinterpret_cast<__half*>(half16);
    for(int j=0;j<16;++j) h[j]=__float2half_rn(v[j]);
  }
  if(row_fast) {
    tile[cb][r][0]=half16[0]; tile[cb][r][1]=half16[1];
    __syncthreads();
    r=threadIdx.x>>3; cb=threadIdx.x&7; row=row0+r; block=cb0+cb;
    half16[0]=tile[cb][r][0]; half16[1]=tile[cb][r][1];
  }
  if(row<rows&&block<blocks) {
    uint4* dst=reinterpret_cast<uint4*>(out+(long)row*columns+16*block);
    dst[0]=half16[0]; dst[1]=half16[1];
  }
}

int bmq_gather_half(const float* x,const long* table,GatherParams p,void* out,int m,int k,cudaStream_t stream) {
  dim3 grid((m+31)/32,(k/16+7)/8);
  gather_half<<<grid,256,0,stream>>>(x,table,p,static_cast<__half*>(out),m,k,p.mode==kConv||p.mode==kDeconv);
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

// ---- F4 / W4b (2026-11-21): quantize once, gather packed blocks (sparse convolutions) ----------------------------
// Sparse operands are offset-major with channels innermost, so with c % 16 == 0 every 16-value block of the operand is
// 16 channels of one source row. Its E4M3 scale and E2M1 values depend only on that source row, so the source is
// quantized once (quantize_rows_f4) and the gather copies 8 packed bytes + 1 scale byte per block
// (gather_packed_f4) instead of re-reading and re-quantizing each source row up to `volume` times. The output is
// byte-identical to gather_pack_tiled; row index n is the zero row (scale of an all-zero block, values 0).
template<class Scale>
__global__ void quantize_rows_f4(const float* x,int n,int c,float global,unsigned long long* bits,uint8_t* scales) {
  int cb=blockIdx.y*blockDim.y+threadIdx.y, row=blockIdx.x*blockDim.x+threadIdx.x, blocks=c/16;
  if(row>n||cb>=blocks) return;
  float v[16];
  if(row==n) { for(int j=0;j<16;++j) v[j]=0.f; }
  else { const float4* s4=reinterpret_cast<const float4*>(x+(long)row*c+16*cb);
         for(int q=0;q<4;++q) { float4 f=__ldg(s4+q); v[4*q]=f.x; v[4*q+1]=f.y; v[4*q+2]=f.z; v[4*q+3]=f.w; } }
  float maximum=0.f;
  for(int j=0;j<16;++j) maximum=fmaxf(maximum,fabsf(v[j]));
  float desired=fmaxf(1.f/512.f,fminf(maximum/(6.f*global),448.f));  // quantize16's arithmetic, unchanged
  Scale sf(desired);
  float scale=float(sf)*global;
  unsigned long long b=0;
  for(int j=0;j<16;j+=2)
    b|=(unsigned long long)cvt_pair(fmaxf(-6.f,fminf(6.f,v[j]/scale)),fmaxf(-6.f,fminf(6.f,v[j+1]/scale)))<<(4*j);
  bits[(long)row*blocks+cb]=b;
  scales[(long)row*blocks+cb]=sf.raw();
}

template<class Scale,class SFLayout>
__global__ void __launch_bounds__(256) gather_packed_f4(const unsigned long long* bits,const uint8_t* qscales,
    const long* table,GatherParams p,uint8_t* packed,Scale* scales,int rows,int columns,uint8_t zero_scale,SFLayout layout) {
  int blocks=columns/16, sb=p.c/16;
  int row=blockIdx.x*32+(threadIdx.x>>3), block=blockIdx.y*8+(threadIdx.x&7);
  if(row>=rows||block>=blocks) return;
  unsigned long long b=0; uint8_t s=zero_scale;
  if(row<p.rows&&16*block<p.k) {
    int offset=block/sb, cb=block%sb;
    long source=table[(long)row*p.volume+offset];  // == p.n: the zero row quantize_rows_f4 wrote
    b=bits[source*sb+cb]; s=qscales[source*sb+cb];
  }
  reinterpret_cast<uint8_t*>(scales)[layout(row,16*block,0)]=s;
  *reinterpret_cast<unsigned long long*>(packed+((long)row*columns+16*block)/2)=b;
}

int bmq_gather_pack_f4(const float* x,const long* table,GatherParams p,void* packed,void* scales,int m,int n,int k,
                       float global,void* scratch,cudaStream_t stream) {
  // scratch: caller-allocated (PyTorch caching allocator), (n+1)*(c/16) 8-byte value blocks then as many scale bytes.
  // The first version used cudaMallocAsync/cudaFreeAsync per call, which cost ~1.3 ms per SECOND frame in wall time.
  using Scale=ElementA::ScaleFactorType;
  if(p.mode!=kSparse||p.c%16!=0) return bmq_gather_pack_tiled(x,table,p,packed,scales,m,n,k,global,stream);
  int sb=p.c/16;
  unsigned long long* bits=static_cast<unsigned long long*>(scratch);
  uint8_t* qs=reinterpret_cast<uint8_t*>(bits+(long)(p.n+1)*sb);
  dim3 qb(32,8), qg((p.n+1+31)/32,(sb+7)/8);
  quantize_rows_f4<Scale><<<qg,qb,0,stream>>>(x,p.n,p.c,global,bits,qs);
  uint8_t zero=Scale(1.f/512.f).raw();  // what quantize16 stores for an all-zero (padding) block
  dim3 grid((m+31)/32,(k/16+7)/8);
  gather_packed_f4<<<grid,256,0,stream>>>(bits,qs,table,p,static_cast<uint8_t*>(packed),static_cast<Scale*>(scales),
      m,k,zero,BmqGatherConfig::tile_atom_to_shape_SFA(cute::make_shape(m,n,k,1)));
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}
