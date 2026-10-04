#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

size_t bmq_scale_bytes(int m, int n, int k, bool operand_a);
size_t bmq_workspace_bytes(int m, int n, int k);
int bmq_nvfp4_forward(const float*, const float*, void*, void*, void*, void*, void*,
                     void*, size_t, float*, float*, int, int, int, cudaStream_t);

std::vector<torch::Tensor> forward(torch::Tensor x, torch::Tensor w, bool reference) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "Same CUDA device required");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32,
              "FP32 input boundary required");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.is_contiguous() && w.is_contiguous(),
              "Contiguous rank-two operands required");
  TORCH_CHECK(x.size(1) == w.size(1), "Projection dimensions differ");
  TORCH_CHECK(x.size(0) > 0 && w.size(0) > 0 && x.size(1) > 0, "Positive dimensions required");
  TORCH_CHECK(x.size(1) % 32 == 0 && w.size(0) % 8 == 0,
              "CUTLASS alignment requires K multiple of 32, N multiple of 8");
  TORCH_CHECK(x.size(0) < INT_MAX && w.size(0) < INT_MAX && x.size(1) < INT_MAX,
              "Dimensions exceed native integer range");
  TORCH_CHECK(x.numel() < INT_MAX && w.numel() < INT_MAX, "Packed indexing exceeds native integer range");
  c10::cuda::CUDAGuard guard(x.device());
  cudaDeviceProp props;
  TORCH_CHECK(cudaGetDeviceProperties(&props, x.get_device()) == cudaSuccess, "CUDA device query failed");
  TORCH_CHECK(props.major == 12 && props.minor == 0, "Native FP4 target is SM120");
  int m=x.size(0), n=w.size(0), k=x.size(1);
  auto bytes=x.options().dtype(torch::kUInt8);
  auto a=torch::empty({m*k/2},bytes), b=torch::empty({n*k/2},bytes);
  auto sa=torch::zeros({int64_t(bmq_scale_bytes(m,n,k,true))},bytes);
  auto sb=torch::zeros({int64_t(bmq_scale_bytes(m,n,k,false))},bytes);
  size_t workspace_size=bmq_workspace_bytes(m,n,k);
  auto workspace=torch::empty({int64_t(workspace_size)},bytes);
  auto output=torch::empty({m,n},x.options().dtype(torch::kBFloat16));
  auto xr=reference ? torch::empty_like(x) : torch::empty({0},x.options());
  auto wr=reference ? torch::empty_like(w) : torch::empty({0},w.options());
  int result=bmq_nvfp4_forward(x.data_ptr<float>(),w.data_ptr<float>(),output.data_ptr(),
      a.data_ptr(),b.data_ptr(),sa.data_ptr(),sb.data_ptr(),workspace.data_ptr(),workspace_size,
      reference ? xr.data_ptr<float>() : nullptr,reference ? wr.data_ptr<float>() : nullptr,
      m,n,k,at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result==0,"CUTLASS native FP4 launch failed with code ",result);
  return {output,xr,wr};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("forward",&forward); }
