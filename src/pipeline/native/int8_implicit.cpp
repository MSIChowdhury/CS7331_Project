#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

struct ConvP8 {
  int n, h, w, c, hout, wout, kh, kw, sh, sw, ph, pw, dh, dw, cout, m;
  float a_in, out_scale;
  int relu;
};
int bmq_quantize_nchw_i8(const float*, int, int, int, float, int8_t*, cudaStream_t);
int bmq_implicit_conv_i8(const int8_t*, const int8_t*, const float*, const float*, ConvP8, float*, int8_t*, cudaStream_t);

// x [n, c, h, w] FP32 -> INT8 NHWC pixel rows [n*h*w, c] at round(x / scale), clamped to +-127.
torch::Tensor quantize_nchw(torch::Tensor x, double scale) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous() && x.dim() == 4, "CUDA FP32 NCHW");
  TORCH_CHECK(x.size(1) % 16 == 0 && scale > 0, "c % 16 == 0 and positive scale required");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({x.size(0) * x.size(2) * x.size(3), x.size(1)}, x.options().dtype(torch::kInt8));
  TORCH_CHECK(bmq_quantize_nchw_i8(x.data_ptr<float>(), x.size(0), x.size(1), x.size(2) * x.size(3), float(scale),
                                   out.data_ptr<int8_t>(), at::cuda::getCurrentCUDAStream()) == 0, "quantize failed");
  return out;
}

// geometry as nvfp4_implicit: [n, h, w, c, cout, kh, kw, sh, sw, ph, pw, dh, dw]. wq [cout, kh*kw*c] INT8,
// wscale [cout] FP32. out_scale > 0: also return the INT8 output at that scale. Returns [FP32 NCHW or empty, INT8 or empty].
std::vector<torch::Tensor> conv(torch::Tensor act, torch::Tensor wq, torch::Tensor wscale, torch::Tensor bias,
                                std::vector<int64_t> geometry, double a_in, bool relu, double out_scale, bool want_nchw) {
  TORCH_CHECK(geometry.size() == 13, "Geometry has 13 entries");
  ConvP8 p;
  p.n = geometry[0]; p.h = geometry[1]; p.w = geometry[2]; p.c = geometry[3]; p.cout = geometry[4];
  p.kh = geometry[5]; p.kw = geometry[6]; p.sh = geometry[7]; p.sw = geometry[8]; p.ph = geometry[9];
  p.pw = geometry[10]; p.dh = geometry[11]; p.dw = geometry[12];
  p.hout = (p.h + 2 * p.ph - p.dh * (p.kh - 1) - 1) / p.sh + 1;
  p.wout = (p.w + 2 * p.pw - p.dw * (p.kw - 1) - 1) / p.sw + 1;
  p.m = p.n * p.hout * p.wout;
  p.a_in = float(a_in); p.relu = relu ? 1 : 0; p.out_scale = out_scale > 0 ? float(out_scale) : 0.f;
  TORCH_CHECK(p.c % 64 == 0 && p.cout % 64 == 0, "c and cout must be multiples of 64");
  for (auto* t : {&act, &wq})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kInt8 && t->is_contiguous(), "Contiguous CUDA int8 required");
  TORCH_CHECK(act.size(0) == long(p.n) * p.h * p.w && act.size(1) == p.c, "Packed input shape mismatch");
  TORCH_CHECK(wq.size(0) == p.cout && wq.size(1) == long(p.kh) * p.kw * p.c, "Weight shape mismatch");
  TORCH_CHECK(wscale.is_cuda() && wscale.scalar_type() == torch::kFloat32 && wscale.numel() == p.cout, "wscale");
  TORCH_CHECK(want_nchw || out_scale > 0, "Nothing to write");
  const float* b = nullptr;
  if (bias.numel()) {
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.numel() == p.cout, "bias");
    b = bias.data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(act.device());
  torch::Tensor out = want_nchw ? torch::empty({p.n, p.cout, p.hout, p.wout}, act.options().dtype(torch::kFloat32))
                                : torch::empty({0}, act.options().dtype(torch::kFloat32));
  torch::Tensor oq = out_scale > 0 ? torch::empty({long(p.m), p.cout}, act.options()) : torch::empty({0}, act.options());
  TORCH_CHECK(bmq_implicit_conv_i8(act.data_ptr<int8_t>(), wq.data_ptr<int8_t>(), wscale.data_ptr<float>(), b, p,
                                   want_nchw ? out.data_ptr<float>() : nullptr,
                                   out_scale > 0 ? oq.data_ptr<int8_t>() : nullptr,
                                   at::cuda::getCurrentCUDAStream()) == 0, "implicit_conv_i8 failed");
  return {out, oq};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_nchw", &quantize_nchw);
  m.def("conv", &conv);
}
