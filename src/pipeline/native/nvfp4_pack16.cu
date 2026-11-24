// 2026-11-24 reviewer revision (STATUS: P16): the pinned two-level NVFP4 packer of nvfp4_packed.cu, reading 2-byte
// (FP16 or BF16) activations instead of FP32. Same arithmetic, same CUTLASS 79a scale-factor layout, so its output feeds
// the unchanged pinned GEMM. nvfp4_packed.cu is hash-pinned by registered families and is not edited.
#define main bmq_upstream_example_main
#include "79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
#undef main
#include <cuda_bf16.h>
#include <cuda_fp16.h>

using BmqConfig16=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template<class Source,class Element,class Scale,class SFLayout>
__global__ void pack_two_level_16(const Source* source,Element* packed,Scale* scales,int rows,int columns,float global,
                                  SFLayout layout) {
  int block=blockIdx.x*blockDim.x+threadIdx.x;
  if(block>=rows*(columns/16)) return;
  int row=block/(columns/16), column=(block%(columns/16))*16;
  float maximum=0.f;
  for(int j=0;j<16;++j) maximum=fmaxf(maximum,fabsf(to_f32(source[row*columns+column+j])));
  float desired=fmaxf(1.f/512.f,fminf(maximum/(6.f*global),448.f));
  Scale sf(desired);
  scales[layout(row,column,0)]=sf;
  float scale=float(sf)*global;
  auto values=cute::subbyte_iterator<Element>(packed);
  for(int j=0;j<16;++j)
    values[row*columns+column+j]=Element(fmaxf(-6.f,fminf(6.f,to_f32(source[row*columns+column+j])/scale)));
}

template<class Source>
static int launch(const void* x,void* packed,void* scales,int m,int n,int k,float global,cudaStream_t stream) {
  auto shape=cute::make_shape(m,n,k,1);
  int blocks=(m*(k/16)+127)/128;
  pack_two_level_16<<<blocks,128,0,stream>>>(static_cast<const Source*>(x),static_cast<ElementA::DataType*>(packed),
      static_cast<ElementA::ScaleFactorType*>(scales),m,k,global,BmqConfig16::tile_atom_to_shape_SFA(shape));
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

size_t bmq_pack16_scale_bytes(int m,int n,int k) {
  return cute::cosize(BmqConfig16::tile_atom_to_shape_SFA(cute::make_shape(m,n,k,1)));
}
int bmq_pack16(const void* x,bool bf16,void* packed,void* scales,int m,int n,int k,float global,cudaStream_t stream) {
  return bf16 ? launch<__nv_bfloat16>(x,packed,scales,m,n,k,global,stream)
              : launch<__half>(x,packed,scales,m,n,k,global,stream);
}
