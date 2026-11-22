# W4b step A — quantize once, gather packed sparse blocks (STATUS 2026-11-21/22)

Packer "f4" (`src/pipeline/native/nvfp4_gather.cu` quantize_rows_f4 + gather_packed_f4; other modes fall back to F3).
Sparse operands are offset-major with channels innermost, so for c % 16 == 0 each 16-value block is 16 channels of one
source row: each source row is quantized once and the gather copies packed blocks, instead of re-quantizing each row
up to `volume` (27) times.

| Claim | First build | Fixed build |
|---|---|---|
| W4b-0 operands byte-identical to F3 (710 layers, 60 sparse, 5 frames x 4 configs) | 0 mismatches | 0 mismatches |
| W4b-0 detections bitwise identical (fused_e2e check, FP4 + FP16*) | 8/8 | 8/8 |
| W4b-1 SECOND data-prep kernels -50% (prof.py) | 2.21 -> 1.75 ms (-21%) | 2.22 -> 1.74 ms (-21%) |
| W4b-3 SECOND backbone faster than F3 (50 frames, paired) | +1.29 [+1.26, +1.32] ms | **-0.125 [-0.154, -0.091] ms** |

First build: scratch taken with cudaMallocAsync/cudaFreeAsync per call (the default pool releases memory each time),
which cost more than the kernels saved; fixed by caching-allocator scratch (`check*`, `measure`, `paired.txt` vs
`fixed-*`). W4b-1 falsified both times: SECOND's dense 2D BEV convolutions, untouched by F4, carry most of its data
prep. Step B (reordering dense-conv K to (kh, kw, c) so they can gather packed blocks too) changes numerics and was
not pursued: even removing all FP4 data prep would leave PP KITTI's fused FP4 backbone (2.60 ms, W4a) only at
production FP16's 1.65 ms.
