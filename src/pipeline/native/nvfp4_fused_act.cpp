#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

size_t bmq_act_input_scale_bytes(int m, int n, int k, bool operand_a);
size_t bmq_act_output_scale_bytes(int m, int n, int k);
size_t bmq_act_workspace_bytes(int m, int n, int k);
int bmq_act_gemm(const void*, const void*, const void*, const void*, void*, void*, const float*, const float*, void*, size_t,
                   int, int, int, float, cudaStream_t);

// FP4 x FP4 -> GELU(alpha * acc + bias) -> FP4 + E4M3 block scales. norm holds 1/global of the output (device scalar, as in CUTLASS 79b).
std::vector<torch::Tensor> fused_gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor b, torch::Tensor sb,
                                      torch::Tensor norm, torch::Tensor bias, int64_t m, int64_t n, int64_t k, double alpha) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && sa.is_cuda() && sb.is_cuda() && norm.is_cuda(), "CUDA operands required");
  TORCH_CHECK(a.numel() == m * k / 2 && b.numel() == n * k / 2, "Packed operand sizes differ");
  TORCH_CHECK(sa.numel() == int64_t(bmq_act_input_scale_bytes(m, n, k, true))
              && sb.numel() == int64_t(bmq_act_input_scale_bytes(m, n, k, false)), "Scale sizes differ");
  TORCH_CHECK(norm.scalar_type() == torch::kFloat32 && norm.numel() == 1, "One FP32 norm constant required");
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.numel() == n, "FP32 bias of length N required");
  TORCH_CHECK(n % 32 == 0, "FP4 output needs N % 32 == 0");
  c10::cuda::CUDAGuard guard(a.device());
  auto bytes = a.options().dtype(torch::kUInt8);
  auto d = torch::empty({m * n / 2}, bytes);
  auto sfd = torch::zeros({int64_t(bmq_act_output_scale_bytes(m, n, k))}, bytes);
  size_t workspace_size = bmq_act_workspace_bytes(m, n, k);
  auto workspace = torch::empty({int64_t(workspace_size)}, bytes);
  int result = bmq_act_gemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), d.data_ptr(), sfd.data_ptr(),
                              norm.data_ptr<float>(), bias.data_ptr<float>(), workspace.data_ptr(), workspace_size, m, n, k, float(alpha),
                              at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result == 0, "CUTLASS fused FP4 launch failed with code ", result);
  return {d, sfd};
}

int64_t output_scale_bytes(int64_t m, int64_t n, int64_t k) { return int64_t(bmq_act_output_scale_bytes(m, n, k)); }
int64_t input_scale_bytes(int64_t m, int64_t n, int64_t k, bool operand_a) {
  return int64_t(bmq_act_input_scale_bytes(m, n, k, operand_a));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_gemm", &fused_gemm);
  m.def("output_scale_bytes", &output_scale_bytes);
  m.def("input_scale_bytes", &input_scale_bytes);
}
