#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

struct ConvP {
  int n, h, w, c, hout, wout, kh, kw, sh, sw, ph, pw, dh, dw, cout, m;
  float alpha, out_global;
  int relu;
};
int bmq_quantize_rows(const float*, int, int, float, uint8_t*, uint8_t*, cudaStream_t);
int bmq_quantize_nchw(const float*, int, int, int, float, const float*, uint8_t*, uint8_t*, cudaStream_t);
int bmq_implicit_conv(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, ConvP, float*,
                      uint8_t*, uint8_t*, const float*, cudaStream_t);

static void check_f32(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous(), "Contiguous CUDA FP32 required");
}

// x [rows, c] FP32 -> (bits uint8 [rows, c/2], scales uint8 [rows, c/16]); c % 16 == 0.
std::vector<torch::Tensor> quantize_rows(torch::Tensor x, double global) {
  check_f32(x);
  TORCH_CHECK(x.dim() == 2 && x.size(1) % 16 == 0 && global > 0, "[rows, 16k] and positive global required");
  c10::cuda::CUDAGuard guard(x.device());
  auto opts = x.options().dtype(torch::kUInt8);
  auto bits = torch::empty({x.size(0), x.size(1) / 2}, opts), scales = torch::empty({x.size(0), x.size(1) / 16}, opts);
  TORCH_CHECK(bmq_quantize_rows(x.data_ptr<float>(), x.size(0), x.size(1), float(global), bits.data_ptr<uint8_t>(),
                                scales.data_ptr<uint8_t>(), at::cuda::getCurrentCUDAStream()) == 0, "quantize_rows failed");
  return {bits, scales};
}

// x [n, c, h, w] FP32 -> packed NHWC pixel rows (bits [n*h*w, c/2], scales [n*h*w, c/16]).
static const float* optional_scale(const torch::Tensor& s, int64_t c) {  // empty -> no equalization
  if (!s.numel()) return nullptr;
  check_f32(s);
  TORCH_CHECK(s.numel() == c, "Equalization vector size");
  return s.data_ptr<float>();
}

// inv_s: empty or [c] FP32, multiplied into x before quantization (A4 equalization).
std::vector<torch::Tensor> quantize_nchw(torch::Tensor x, double global, torch::Tensor inv_s) {
  check_f32(x);
  TORCH_CHECK(x.dim() == 4 && x.size(1) % 16 == 0 && global > 0, "NCHW with c % 16 == 0 and positive global required");
  c10::cuda::CUDAGuard guard(x.device());
  long pix = x.size(0) * x.size(2) * x.size(3);
  auto opts = x.options().dtype(torch::kUInt8);
  auto bits = torch::empty({pix, x.size(1) / 2}, opts), scales = torch::empty({pix, x.size(1) / 16}, opts);
  TORCH_CHECK(bmq_quantize_nchw(x.data_ptr<float>(), x.size(0), x.size(1), x.size(2) * x.size(3), float(global),
                                optional_scale(inv_s, x.size(1)), bits.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
                                at::cuda::getCurrentCUDAStream()) == 0, "quantize_nchw failed");
  return {bits, scales};
}

// geometry: [n, h, w, c, cout, kh, kw, sh, sw, ph, pw, dh, dw]. Weights packed rows [cout, kh*kw*c] in (kh, kw, c)
// order. Returns [FP32 NCHW output or empty, packed bits or empty, packed scales or empty].
std::vector<torch::Tensor> conv(torch::Tensor abits, torch::Tensor ascales, torch::Tensor wbits, torch::Tensor wscales,
                                torch::Tensor bias, std::vector<int64_t> geometry, double alpha, bool relu,
                                double out_global, bool want_nchw, torch::Tensor out_inv_s) {
  TORCH_CHECK(geometry.size() == 13, "Geometry has 13 entries");
  ConvP p;
  p.n = geometry[0]; p.h = geometry[1]; p.w = geometry[2]; p.c = geometry[3]; p.cout = geometry[4];
  p.kh = geometry[5]; p.kw = geometry[6]; p.sh = geometry[7]; p.sw = geometry[8]; p.ph = geometry[9];
  p.pw = geometry[10]; p.dh = geometry[11]; p.dw = geometry[12];
  p.hout = (p.h + 2 * p.ph - p.dh * (p.kh - 1) - 1) / p.sh + 1;
  p.wout = (p.w + 2 * p.pw - p.dw * (p.kw - 1) - 1) / p.sw + 1;
  p.m = p.n * p.hout * p.wout;
  p.alpha = float(alpha); p.relu = relu ? 1 : 0; p.out_global = float(out_global);
  long K = long(p.kh) * p.kw * p.c;
  TORCH_CHECK(p.c % 64 == 0 && p.cout % 64 == 0, "c and cout must be multiples of 64");
  for (auto* t : {&abits, &ascales, &wbits, &wscales})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kUInt8 && t->is_contiguous(), "Contiguous CUDA uint8 required");
  TORCH_CHECK(abits.size(0) == long(p.n) * p.h * p.w && abits.size(1) == p.c / 2 && ascales.size(1) == p.c / 16,
              "Packed input shape mismatch");
  TORCH_CHECK(wbits.size(0) == p.cout && wbits.size(1) == K / 2 && wscales.size(1) == K / 16, "Packed weight mismatch");
  TORCH_CHECK(want_nchw || out_global > 0, "Nothing to write");
  const float* b = nullptr;
  if (bias.numel()) { check_f32(bias); TORCH_CHECK(bias.numel() == p.cout, "Bias size"); b = bias.data_ptr<float>(); }
  c10::cuda::CUDAGuard guard(abits.device());
  auto f32 = abits.options().dtype(torch::kFloat32), u8 = abits.options();
  torch::Tensor out = want_nchw ? torch::empty({p.n, p.cout, p.hout, p.wout}, f32) : torch::empty({0}, f32);
  torch::Tensor obits = out_global > 0 ? torch::empty({long(p.m), p.cout / 2}, u8) : torch::empty({0}, u8);
  torch::Tensor oscales = out_global > 0 ? torch::empty({long(p.m), p.cout / 16}, u8) : torch::empty({0}, u8);
  TORCH_CHECK(bmq_implicit_conv(abits.data_ptr<uint8_t>(), ascales.data_ptr<uint8_t>(), wbits.data_ptr<uint8_t>(),
                                wscales.data_ptr<uint8_t>(), b, p, want_nchw ? out.data_ptr<float>() : nullptr,
                                out_global > 0 ? obits.data_ptr<uint8_t>() : nullptr,
                                out_global > 0 ? oscales.data_ptr<uint8_t>() : nullptr, optional_scale(out_inv_s, p.cout),
                                at::cuda::getCurrentCUDAStream()) == 0, "implicit_conv failed");
  return {out, obits, oscales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_rows", &quantize_rows);
  m.def("quantize_nchw", &quantize_nchw);
  m.def("conv", &conv);
}
