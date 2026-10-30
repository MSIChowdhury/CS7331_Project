// Two-level NVFP4 (E2M1 values, 16-element E4M3 block scales, FP32 global
// scale) around the unchanged CUTLASS v3.9.2 example 79a SM120 GEMM.
// Weights are packed once; activations are packed inside every call.
#define main bmq_upstream_example_main
#include "79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
#undef main

using BmqConfig=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

size_t bmq_packed_scale_bytes(int m,int n,int k,bool operand_a) {
  auto shape=cute::make_shape(m,n,k,1);
  return operand_a ? cute::cosize(BmqConfig::tile_atom_to_shape_SFA(shape))
                   : cute::cosize(BmqConfig::tile_atom_to_shape_SFB(shape));
}
static typename Gemm::Arguments packed_arguments(int m,int n,int k,const void* a,const void* b,
    const void* sa,const void* sb,void* d,float alpha) {
  auto shape=cute::make_shape(m,n,k,1);
  return {cutlass::gemm::GemmUniversalMode::kGemm,shape,
    {static_cast<const ElementA::DataType*>(a),cutlass::make_cute_packed_stride(StrideA{}, {m,k,1}),
     static_cast<const ElementB::DataType*>(b),cutlass::make_cute_packed_stride(StrideB{}, {n,k,1}),
     static_cast<const ElementA::ScaleFactorType*>(sa),BmqConfig::tile_atom_to_shape_SFA(shape),
     static_cast<const ElementB::ScaleFactorType*>(sb),BmqConfig::tile_atom_to_shape_SFB(shape)},
    {{alpha,0.f},static_cast<ElementC*>(d),cutlass::make_cute_packed_stride(StrideC{}, {m,n,1}),
      static_cast<ElementD*>(d),cutlass::make_cute_packed_stride(StrideD{}, {m,n,1})}};
}
size_t bmq_packed_workspace_bytes(int m,int n,int k) {
  return Gemm::get_workspace_size(packed_arguments(m,n,k,nullptr,nullptr,nullptr,nullptr,nullptr,1.f));
}
template<class Element,class Scale,class SFLayout>
__global__ void pack_two_level(const float* source,Element* packed,Scale* scales,float* reference,
                               int rows,int columns,float global,SFLayout layout) {
  int block=blockIdx.x*blockDim.x+threadIdx.x;
  if(block>=rows*(columns/16)) return;
  int row=block/(columns/16), column=(block%(columns/16))*16;
  float maximum=0.f;
  for(int j=0;j<16;++j) maximum=fmaxf(maximum,fabsf(source[row*columns+column+j]));
  // Block scale is stored relative to the frozen global scale and saturates at E4M3 max.
  float desired=fmaxf(1.f/512.f,fminf(maximum/(6.f*global),448.f));
  Scale sf(desired);
  scales[layout(row,column,0)]=sf;
  float scale=float(sf)*global;
  auto values=cute::subbyte_iterator<Element>(packed);
  for(int j=0;j<16;++j) {
    float input=source[row*columns+column+j];
    Element quantized(fmaxf(-6.f,fminf(6.f,input/scale)));
    // One thread owns each 16-value block, so packed-byte updates cannot race.
    values[row*columns+column+j]=quantized;
    if(reference) reference[row*columns+column+j]=float(quantized)*scale;
  }
}
int bmq_pack(const float* x,void* packed,void* scales,float* reference,int m,int n,int k,
             bool operand_a,float global,cudaStream_t stream) {
  auto shape=cute::make_shape(m,n,k,1);
  int rows=operand_a ? m : n;
  int blocks=(rows*(k/16)+127)/128;
  if(operand_a)
    pack_two_level<<<blocks,128,0,stream>>>(x,static_cast<ElementA::DataType*>(packed),
        static_cast<ElementA::ScaleFactorType*>(scales),reference,rows,k,global,
        BmqConfig::tile_atom_to_shape_SFA(shape));
  else
    pack_two_level<<<blocks,128,0,stream>>>(x,static_cast<ElementB::DataType*>(packed),
        static_cast<ElementB::ScaleFactorType*>(scales),reference,rows,k,global,
        BmqConfig::tile_atom_to_shape_SFB(shape));
  return cudaGetLastError()==cudaSuccess ? 0 : -1;
}
int bmq_packed_gemm(const void* a,const void* sa,const void* b,const void* sb,void* d,
                    void* workspace,size_t workspace_size,int m,int n,int k,float alpha,
                    cudaStream_t stream) {
  Gemm gemm;
  auto arguments=packed_arguments(m,n,k,a,b,sa,sb,d,alpha);
  auto status=gemm.can_implement(arguments);
  if(status!=cutlass::Status::kSuccess) return int(status);
  if(workspace_size<Gemm::get_workspace_size(arguments)) return -2;
  status=gemm.initialize(arguments,workspace,stream);
  if(status!=cutlass::Status::kSuccess) return int(status);
  status=gemm.run(stream);
  return status==cutlass::Status::kSuccess ? 0 : int(status);
}
