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
int bmq_gather_pack_tiled(const float*, const long*, GatherParams, void*, void*, int, int, int, float, cudaStream_t);
int bmq_gather_pack_f4(const float*, const long*, GatherParams, void*, void*, int, int, int, float, void*, cudaStream_t);
unsigned long long bmq_selftest_cvt(unsigned* first);
int bmq_gather_half(const float*, const long*, GatherParams, void*, int, int, cudaStream_t);
int bmq_epilogue(const void*, bool, long, const float*, const float*, int, int, int, int, int, int, int, int, float*,
                 cudaStream_t);

// Packs the padded [m, k_padded] A operand described by geometry (see nvfp4_gather.cu) straight from x.
// geometry: [mode, rows, k, n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, hout, wout, volume].
std::vector<torch::Tensor> gather_pack(torch::Tensor x, torch::Tensor table, std::vector<int64_t> geometry,
                                       int64_t m, int64_t n, int64_t k, double global, int64_t packer) {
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
  TORCH_CHECK(packer >= 0 && packer <= 3, "packer: 0 = F1, 1 = F2, 2 = F3, 3 = F4");
  if (packer == 3 && p.mode == 3 && p.c % 16 == 0) {  // F4: quantize once into caching-allocator scratch, gather packed
    auto scratch = torch::empty({(int64_t(p.n) + 1) * (p.c / 16) * 9}, bytes);
    TORCH_CHECK(bmq_gather_pack_f4(x.data_ptr<float>(), indices, p, packed.data_ptr(), scales.data_ptr(), m, n, k,
                float(global), scratch.data_ptr(), at::cuda::getCurrentCUDAStream().stream()) == 0, "F4 launch failed");
    return {packed, scales};
  }
  auto launch = packer >= 2 ? bmq_gather_pack_tiled : packer == 1 ? bmq_gather_pack_fast : bmq_gather_pack;  // same outputs
  int result = launch(x.data_ptr<float>(), indices, p, packed.data_ptr(), scales.data_ptr(), m, n, k,
                      float(global), at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result == 0, "NVFP4 gather-pack launch failed");
  return {packed, scales};
}

// GEMM output [m, padded_n] (BF16 or FP16, row stride ld) -> FP32 in the next module's layout (see nvfp4_gather.cu).
// mode 0: [rows, n]; 1: conv NCHW [nb, n, h, w] (h, w = output size); 2: deconv [nb, n/(kh*kw), h*kh, w*kw].
torch::Tensor epilogue(torch::Tensor raw, torch::Tensor bias, torch::Tensor bias2, int64_t mode, int64_t rows, int64_t n,
                       int64_t nb, int64_t h, int64_t w, int64_t kh, int64_t kw) {
  TORCH_CHECK(raw.is_cuda() && raw.dim() == 2 && raw.stride(1) == 1 && raw.size(0) >= rows && raw.size(1) >= n,
              "GEMM output [m, padded_n] with unit column stride required");
  TORCH_CHECK(raw.scalar_type() == torch::kBFloat16 || raw.scalar_type() == torch::kFloat16, "BF16 or FP16 GEMM output");
  for (auto* b : {&bias, &bias2})
    TORCH_CHECK(!b->defined() || b->numel() == 0 || (b->is_cuda() && b->scalar_type() == torch::kFloat32 && b->is_contiguous()),
                "FP32 contiguous bias required");
  TORCH_CHECK(mode == 0 || (mode == 1 && rows == nb * h * w) || (mode == 2 && rows == nb * h * w && n % (kh * kw) == 0),
              "Epilogue geometry mismatch");
  TORCH_CHECK(bias.numel() == 0 || bias.numel() == n, "GEMM bias has n entries");
  TORCH_CHECK(bias2.numel() == 0 || (mode == 2 && bias2.numel() == n / (kh * kw)), "Module bias is per deconv channel");
  c10::cuda::CUDAGuard guard(raw.device());
  auto options = raw.options().dtype(torch::kFloat32);
  auto y = mode == 0 ? torch::empty({rows, n}, options) : mode == 1 ? torch::empty({nb, n, h, w}, options)
                     : torch::empty({nb, n / (kh * kw), h * kh, w * kw}, options);
  const float* b1 = bias.numel() ? bias.data_ptr<float>() : nullptr;
  const float* b2 = bias2.numel() ? bias2.data_ptr<float>() : nullptr;
  int result = bmq_epilogue(raw.data_ptr(), raw.scalar_type() == torch::kBFloat16, raw.stride(0), b1, b2, int(mode),
                            int(rows), int(n), int(nb), int(h), int(w), int(kh), int(kw), y.data_ptr<float>(),
                            at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(result == 0, "Epilogue launch failed");
  return y;
}

// FP16 [m, k] operand (k padded, multiple of 16) gathered from FP32 x, same geometry as gather_pack.
torch::Tensor gather_half(torch::Tensor x, torch::Tensor table, std::vector<int64_t> geometry, int64_t m, int64_t k) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous(), "Contiguous CUDA FP32 input required");
  TORCH_CHECK(geometry.size() == 18 && k % 16 == 0 && m > 0 && m * k < INT_MAX, "Geometry / padded shape");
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
  auto out = torch::empty({m, k}, x.options().dtype(torch::kFloat16));
  TORCH_CHECK(bmq_gather_half(x.data_ptr<float>(), indices, p, out.data_ptr(), int(m), int(k),
                              at::cuda::getCurrentCUDAStream().stream()) == 0, "FP16 gather launch failed");
  return out;
}

std::vector<int64_t> selftest_cvt() {
  unsigned first = 0;
  unsigned long long count = bmq_selftest_cvt(&first);
  return {int64_t(count), int64_t(first)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_pack", &gather_pack, pybind11::arg("x"), pybind11::arg("table"), pybind11::arg("geometry"),
        pybind11::arg("m"), pybind11::arg("n"), pybind11::arg("k"), pybind11::arg("global"), pybind11::arg("packer") = 0);
  m.def("epilogue", &epilogue);
  m.def("gather_half", &gather_half);
  m.def("selftest_cvt", &selftest_cvt);
}
