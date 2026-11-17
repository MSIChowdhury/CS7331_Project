// Variant of nvfp4_fused.cu: epilogue applies per-channel bias and GELU before writing NVFP4.
// NVFP4 GEMM whose epilogue writes NVFP4 (E2M1 values + E4M3 16-element block scales), so the next layer's
// activation is already packed and no separate packing pass runs. Type configuration follows CUTLASS v3.9.2
// example 79b (SM120); the output scale type is E4M3 instead of the example's UE8M0 so the output is valid
// NVFP4 input for the next GEMM (nv_float4_t's scale type).
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/epilogue/thread/activation.h"
using namespace cute;

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementD = cutlass::float_e2m1_t;
using ElementSFD = cutlass::float_ue4m3_t;
using ElementC = cutlass::bfloat16_t;
using LayoutATag = cutlass::layout::RowMajor;
using LayoutBTag = cutlass::layout::ColumnMajor;
using LayoutCTag = cutlass::layout::RowMajor;
using LayoutDTag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32, AlignmentB = 32;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
using BmqTile = Shape<_128,_128,_128>;
using BmqCluster = Shape<_1,_1,_1>;
constexpr int SFVec = 16;
using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
    cutlass::epilogue::thread::GELU, SFVec, ElementD, float, ElementSFD, LayoutDTag, float, ElementC>;
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, BmqTile, BmqCluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    ElementC, LayoutCTag, AlignmentC, ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto, FusionOperation>::CollectiveOp;
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
    ElementA, LayoutATag, AlignmentA, ElementB, LayoutBTag, AlignmentB, float, BmqTile, BmqCluster,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using StrideD = typename Gemm::GemmKernel::StrideD;
using Cfg = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using SfdCfg = cutlass::detail::Sm1xxBlockScaledOutputConfig<SFVec>;

size_t bmq_act_input_scale_bytes(int m, int n, int k, bool operand_a) {
  auto shape = cute::make_shape(m, n, k, 1);
  return operand_a ? cute::cosize(Cfg::tile_atom_to_shape_SFA(shape)) : cute::cosize(Cfg::tile_atom_to_shape_SFB(shape));
}
size_t bmq_act_output_scale_bytes(int m, int n, int k) {
  return cute::size(cute::filter_zeros(SfdCfg::tile_atom_to_shape_SFD(cute::make_shape(m, n, k, 1))));
}
static typename Gemm::Arguments act_arguments(int m, int n, int k, const void* a, const void* sa, const void* b,
    const void* sb, void* d, void* sfd, const float* norm, const float* bias, float alpha) {
  auto shape = cute::make_shape(m, n, k, 1);
  typename Gemm::Arguments arguments{cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
    {static_cast<const ElementA::DataType*>(a), cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1}),
     static_cast<const ElementB::DataType*>(b), cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1}),
     static_cast<const ElementA::ScaleFactorType*>(sa), Cfg::tile_atom_to_shape_SFA(shape),
     static_cast<const ElementB::ScaleFactorType*>(sb), Cfg::tile_atom_to_shape_SFB(shape)},
    {{alpha, 0.f}, nullptr, cutlass::make_cute_packed_stride(StrideC{}, {m, n, 1}),
     static_cast<ElementD*>(d), cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1})}};
  arguments.epilogue.thread.block_scale_factor_ptr = static_cast<ElementSFD*>(sfd);
  arguments.epilogue.thread.norm_constant_ptr = norm;
  arguments.epilogue.thread.bias_ptr = bias;
  return arguments;
}
size_t bmq_act_workspace_bytes(int m, int n, int k) {
  return Gemm::get_workspace_size(act_arguments(m, n, k, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1.f));
}
int bmq_act_gemm(const void* a, const void* sa, const void* b, const void* sb, void* d, void* sfd, const float* norm, const float* bias,
                   void* workspace, size_t workspace_size, int m, int n, int k, float alpha, cudaStream_t stream) {
  Gemm gemm;
  auto arguments = act_arguments(m, n, k, a, sa, b, sb, d, sfd, norm, bias, alpha);
  auto status = gemm.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) return int(status);
  if (workspace_size < Gemm::get_workspace_size(arguments)) return -2;
  status = gemm.initialize(arguments, workspace, stream);
  if (status != cutlass::Status::kSuccess) return int(status);
  status = gemm.run(stream);
  return status == cutlass::Status::kSuccess ? 0 : int(status);
}
