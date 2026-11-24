// Binding for nvfp4_pack16.cu: pack16(x FP16/BF16 [m, k], m, n, global) -> [packed E2M1, E4M3 scales] in the layout of
// the pinned packer's operand A, for the pinned GEMM (src/pipeline/fast_lowering.load_cached_fp4().gemm).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>

size_t bmq_pack16_scale_bytes(int m, int n, int k);
int bmq_pack16(const void*, bool, void*, void*, int, int, int, float, cudaStream_t);

std::vector<torch::Tensor> pack16(torch::Tensor x, int64_t m, int64_t n, double global) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
              (x.scalar_type() == torch::kHalf || x.scalar_type() == torch::kBFloat16),
              "Contiguous CUDA FP16/BF16 rank-two operand required");
  int64_t k = x.size(1);
  TORCH_CHECK(x.size(0) == m && k % 32 == 0 && n % 8 == 0 && m * k < INT_MAX && global > 0, "Bad shape or scale");
  c10::cuda::CUDAGuard guard(x.device());
  auto bytes = x.options().dtype(torch::kUInt8);
  auto packed = torch::empty({m * k / 2}, bytes);
  auto scales = torch::zeros({int64_t(bmq_pack16_scale_bytes(m, n, k))}, bytes);
  TORCH_CHECK(bmq_pack16(x.data_ptr(), x.scalar_type() == torch::kBFloat16, packed.data_ptr(), scales.data_ptr(), m, n,
                         k, float(global), at::cuda::getCurrentCUDAStream().stream()) == 0, "pack16 launch failed");
  return {packed, scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("pack16", &pack16); }
