#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

struct GatherParams {
  int mode, rows, k;
  int n, c, h, w;
  int kh, kw, sh, sw, ph, pw, dh, dw, hout, wout, volume;
};
size_t bmq_gather_scale_bytes(int m, int n, int k);
int bmq_gather_pack(const float*, const long*, GatherParams, void*, void*, int, int, int, float, cudaStream_t);
int bmq_gather_pack_fast(const float*, const long*, GatherParams, void*, void*, int, int, int, float, cudaStream_t);

// Packs the padded [m, k_padded] A operand described by geometry (see nvfp4_gather.cu) straight from x.
// geometry: [mode, rows, k, n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, hout, wout, volume].
std::vector<torch::Tensor> gather_pack(torch::Tensor x, torch::Tensor table, std::vector<int64_t> geometry,
                                       int64_t m, int64_t n, int64_t k, double global, bool fast) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous(), "Contiguous CUDA FP32 input required");
  TORCH_CHECK(geometry.size() == 18, "Geometry has 18 entries");
  TORCH_CHECK(k % 32 == 0 && n % 8 == 0 && m % 32 == 0 && m > 0, "Padded GEMM shape required");
  TORCH_CHECK(m * k < INT_MAX, "Packed indexing exceeds native integer range");
  TORCH_CHECK(global > 0, "Positive global scale required");
  GatherParams p;
  int* fields = &p.mode;
  for (int i = 0; i < 18; ++i) fields[i] = int(geometry[i]);
  TORCH_CHECK(p.rows <= m && p.k <= k, "Operand larger than the padded shape");
  const long* indices = nullptr;
  if (p.mode == 3) {
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kLong && table.is_contiguous()
                && table.numel() == int64_t(p.rows) * p.volume, "Sparse gather table [rows, volume] int64 required");
    indices = reinterpret_cast<const long*>(table.data_ptr<int64_t>());
  }
  c10::cuda::CUDAGuard guard(x.device());
  auto bytes = x.options().dtype(torch::kUInt8);
  auto packed = torch::empty({m * k / 2}, bytes);
  auto scales = torch::zeros({int64_t(bmq_gather_scale_bytes(m, n, k))}, bytes);
  auto launch = fast ? bmq_gather_pack_fast : bmq_gather_pack;  // F2 kernel or F1 kernel, same outputs
  int result = launch(x.data_ptr<float>(), indices, p, packed.data_ptr(), scales.data_ptr(), m, n, k,
                      float(global), at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result == 0, "NVFP4 gather-pack launch failed");
  return {packed, scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_pack", &gather_pack, pybind11::arg("x"), pybind11::arg("table"), pybind11::arg("geometry"),
        pybind11::arg("m"), pybind11::arg("n"), pybind11::arg("k"), pybind11::arg("global"), pybind11::arg("fast") = false);
}
