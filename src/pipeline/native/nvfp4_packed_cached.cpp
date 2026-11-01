#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

size_t bmq_packed_scale_bytes(int m, int n, int k, bool operand_a);
size_t bmq_packed_workspace_bytes(int m, int n, int k);
int bmq_pack(const float*, void*, void*, float*, int, int, int, bool, float, cudaStream_t);
int bmq_packed_gemm(const void*, const void*, const void*, const void*, void*, void*, size_t,
                    int, int, int, float, cudaStream_t);

// Identical to nvfp4_packed.cpp except that the SM120 device check is made once per device:
// cudaGetDeviceProperties costs ~0.7 ms of host time per call (fast_lowering.py, 2026-10-31).
static void check_device(const torch::Tensor& x) {
  static bool verified[64] = {false};
  int device = x.get_device();
  TORCH_CHECK(device >= 0 && device < 64, "Unsupported CUDA device index");
  if (verified[device]) return;
  cudaDeviceProp props;
  TORCH_CHECK(cudaGetDeviceProperties(&props, device) == cudaSuccess, "CUDA device query failed");
  TORCH_CHECK(props.major == 12 && props.minor == 0, "Native FP4 target is SM120");
  verified[device] = true;
}

// Packs rows of an FP32 operand into E2M1 values plus E4M3 block scales.
std::vector<torch::Tensor> pack(torch::Tensor x, int64_t m, int64_t n, bool operand_a,
                                double global, bool reference) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.dim() == 2 && x.is_contiguous(),
              "Contiguous CUDA FP32 rank-two operand required");
  int64_t k = x.size(1);
  TORCH_CHECK(x.size(0) == (operand_a ? m : n), "Operand rows differ from the GEMM shape");
  TORCH_CHECK(k % 32 == 0 && n % 8 == 0 && m > 0, "CUTLASS alignment requires K%32==0 and N%8==0");
  TORCH_CHECK(m * k < INT_MAX && n * k < INT_MAX, "Packed indexing exceeds native integer range");
  TORCH_CHECK(global > 0, "Positive global scale required");
  c10::cuda::CUDAGuard guard(x.device());
  check_device(x);
  auto bytes = x.options().dtype(torch::kUInt8);
  auto packed = torch::empty({x.size(0) * k / 2}, bytes);
  auto scales = torch::zeros({int64_t(bmq_packed_scale_bytes(m, n, k, operand_a))}, bytes);
  auto restored = reference ? torch::empty_like(x) : torch::empty({0}, x.options());
  int result = bmq_pack(x.data_ptr<float>(), packed.data_ptr(), scales.data_ptr(),
                        reference ? restored.data_ptr<float>() : nullptr, m, n, k, operand_a,
                        float(global), at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result == 0, "NVFP4 packing launch failed");
  return {packed, scales, restored};
}

torch::Tensor gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor b, torch::Tensor sb,
                   int64_t m, int64_t n, int64_t k, double alpha) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && sa.is_cuda() && sb.is_cuda(), "CUDA operands required");
  TORCH_CHECK(a.numel() == m * k / 2 && b.numel() == n * k / 2, "Packed operand sizes differ");
  TORCH_CHECK(sa.numel() == int64_t(bmq_packed_scale_bytes(m, n, k, true))
              && sb.numel() == int64_t(bmq_packed_scale_bytes(m, n, k, false)), "Scale sizes differ");
  c10::cuda::CUDAGuard guard(a.device());
  auto output = torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
  size_t workspace_size = bmq_packed_workspace_bytes(m, n, k);
  auto workspace = torch::empty({int64_t(workspace_size)}, a.options().dtype(torch::kUInt8));
  int result = bmq_packed_gemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(),
                               output.data_ptr(), workspace.data_ptr(), workspace_size, m, n, k,
                               float(alpha), at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result == 0, "CUTLASS native FP4 launch failed with code ", result);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack", &pack);
  m.def("gemm", &gemm);
}
