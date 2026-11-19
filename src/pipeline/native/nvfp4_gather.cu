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
