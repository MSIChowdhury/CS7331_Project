// Reuse NVIDIA CUTLASS v3.9.2 example 79a without changing its GEMM kernel.
// Upstream BSD-3-Clause source and license remain in /opt/cutlass.
#define main bmq_upstream_example_main
#include "79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
#undef main

size_t bmq_scale_bytes(int m,int n,int k,bool operand_a) {
  using Config=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  auto shape=cute::make_shape(m,n,k,1);
  return operand_a ? cute::cosize(Config::tile_atom_to_shape_SFA(shape))
                   : cute::cosize(Config::tile_atom_to_shape_SFB(shape));
}
typename Gemm::Arguments bmq_arguments(int m,int n,int k,void* a,void* b,void* sa,void* sb,void* d) {
  using Config=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  auto shape=cute::make_shape(m,n,k,1);
  return {cutlass::gemm::GemmUniversalMode::kGemm,shape,
    {static_cast<ElementA::DataType*>(a),cutlass::make_cute_packed_stride(StrideA{}, {m,k,1}),
     static_cast<ElementB::DataType*>(b),cutlass::make_cute_packed_stride(StrideB{}, {n,k,1}),
     static_cast<ElementA::ScaleFactorType*>(sa),Config::tile_atom_to_shape_SFA(shape),
     static_cast<ElementB::ScaleFactorType*>(sb),Config::tile_atom_to_shape_SFB(shape)},
    {{1.f,0.f},static_cast<ElementC*>(d),cutlass::make_cute_packed_stride(StrideC{}, {m,n,1}),
      static_cast<ElementD*>(d),cutlass::make_cute_packed_stride(StrideD{}, {m,n,1})}};
}
size_t bmq_workspace_bytes(int m,int n,int k) {
  return Gemm::get_workspace_size(bmq_arguments(m,n,k,nullptr,nullptr,nullptr,nullptr,nullptr));
}
template<class SFLayout>
__global__ void pack_fp4(const float* source,ElementA::DataType* packed,
                        ElementA::ScaleFactorType* scales,float* reference,
                        int rows,int columns,SFLayout layout) {
  int block=blockIdx.x*blockDim.x+threadIdx.x;
  if(block>=rows*(columns/16)) return;
  int row=block/(columns/16), column=(block%(columns/16))*16;
  float maximum=0.f;
  for(int j=0;j<16;++j) maximum=fmaxf(maximum,fabsf(source[row*columns+column+j]));
  // E2M1 data with positive E4M3 block scales; global double scale is fixed to 1.
  float desired=fmaxf(1.f/512.f,fminf(maximum/6.f,448.f));
  ElementA::ScaleFactorType sf(desired);
  scales[layout(row,column,0)]=sf;
  float scale=float(sf);
  auto values=cute::subbyte_iterator<ElementA::DataType>(packed);
  for(int j=0;j<16;++j) {
    float input=source[row*columns+column+j];
    ElementA::DataType quantized(fmaxf(-6.f,fminf(6.f,input/scale)));
    // A thread owns all 16 values in a block, so packed-byte updates cannot race.
    values[row*columns+column+j]=quantized;
    if(reference) reference[row*columns+column+j]=float(quantized)*scale;
  }
}
int bmq_nvfp4_forward(const float* x,const float* w,void* d,void* a,void* b,void* sa,void* sb,
                     void* workspace,size_t workspace_size,float* xr,float* wr,
                     int m,int n,int k,cudaStream_t stream) {
  using Config=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  auto shape=cute::make_shape(m,n,k,1);
  auto la=Config::tile_atom_to_shape_SFA(shape), lb=Config::tile_atom_to_shape_SFB(shape);
  pack_fp4<<<(m*(k/16)+127)/128,128,0,stream>>>(x,static_cast<ElementA::DataType*>(a),
       static_cast<ElementA::ScaleFactorType*>(sa),xr,m,k,la);
  pack_fp4<<<(n*(k/16)+127)/128,128,0,stream>>>(w,static_cast<ElementB::DataType*>(b),
       static_cast<ElementB::ScaleFactorType*>(sb),wr,n,k,lb);
  if(cudaGetLastError()!=cudaSuccess) return -1;
  Gemm gemm;
  auto arguments=bmq_arguments(m,n,k,a,b,sa,sb,d);
  auto status=gemm.can_implement(arguments);
  if(status!=cutlass::Status::kSuccess) return int(status);
  if(workspace_size<Gemm::get_workspace_size(arguments)) return -2;
  status=gemm.initialize(arguments,workspace,stream);
  if(status!=cutlass::Status::kSuccess) return int(status);
  status=gemm.run(stream);
  return status==cutlass::Status::kSuccess ? 0 : int(status);
}
