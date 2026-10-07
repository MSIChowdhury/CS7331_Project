# INT4 scope decision — prepared for review, not applied

The current contract requires four configurations × six native precision tiers = 24 accepted cells. It requires signed INT4 weighted arithmetic, not a virtual PTX label or INT4 values multiplied by INT8 hardware.

The bounded audit compiled 16 routes and executed 10 on the RTX 5080. Both signed INT4 MMA forms execute S8/S8 arithmetic across sm_120/sm_120a, O0/O2/O3 and driver JIT from portable compute_80 PTX. Static sm_80/sm_89 controls emit S4/S4; sm_90 emits S8/S8. Older-target controls were compiled only, not run on other GPUs. These results close the tested settings as a native-INT4 remedy, without asserting that every possible future toolchain lacks such a path.

NVIDIA documents removal of experimental signed/unsigned sub-byte WMMA variants at sm_90. This is API-specific context, not by itself proof about every warp-MMA lowering: [CUDA 12.8 sub-byte operations](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#sub-byte-operations).

## Option A — five native tiers (recommended)

- Keep RTX 5080 and all four committed pipeline/dataset configurations.
- Active tiers: FP16, BF16, FP8 E4M3, signed INT8, FP4 E2M1.
- Required measurement grid: 20 cells. Remove the four native INT4 cells from the active acceptance requirement, retaining their unsupported historical evidence.
- Remaining unimplemented native paths: PointPillars/KITTI FP4; PointPillars/nuScenes FP4; SECOND/KITTI BF16, FP8, FP4; DSVT/KITTI FP8, INT8, FP4 (eight).
- Keep exactly the existing figure/table catalog, with precision-axis labels/captions updated for five native tiers. Keep rule-based and kernel-weighted TQL autotuners and the same exogenous precision rule.
- Recompute the proposal/resource statement for the revised sweep. A 5/6 sweep factor does not automatically scale full-validation or other fixed costs.
- Record explicit approval in a new scope artifact; update methodology, precision contract, active experiment planner/gate and report wording consistently. Preserve historical configuration source hashes and evidence.
- A5 still requires acceptance of every active cell. No ready flag is bypassed.

## Option B — six quantization regimes, one explicitly emulated

- Keep all four configurations and 24 nominal regimes.
- Rename the sixth regime to signed W4A4 quantization with INT8 physical execution. Never label it native INT4 or infer throughput from native INT4 peak.
- Declare its value range, scaling, storage/packing representation, INT8 multiplication and all unpacking/conversion costs. Native signed INT4 operands are no longer required for this one regime.
- Build and fully evaluate all four sixth-regime backends; the existing synthetic probe is not a detector implementation.
- Update native-precision claims, theoretical comparisons, methodology, precision contract and captions before measurement.
- This retains more implementation work and changes the meaning of the precision comparison; it is not the recommended route.

## Current authorization boundary

Neither option has been applied. PRECISION_CONTRACT.md says: “Unsupported cells remain visible and untestable until implemented or an explicit scope revision is approved.” It also requires all 24 current cells and Phase A review before the full study. The current runner, inventory and gates are preserved while awaiting a decision.

No additional GPU, dataset, detector, trained policy or research axis is proposed.
