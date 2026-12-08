"""X4 (STATUS 2026-12-07, pre-registered): port an NVFP4-output epilogue into the CUTLASS 4.9 sm_120 block-scaled
implicit-GEMM fprop (blackwell_geforce example, a2-cutlass/upstream copy, unmodified). CUTLASS 4.9 has this epilogue
only for SM100 (tcgen05, thread-local rows); on sm_120 the accumulator fragment spreads 16 channels over lanes, so the
port quantizes from the FP16 epilogue staging tile in shared memory instead: after each subtile's R2S copy and barrier,
each of the 128 epilogue threads takes 16 channels of one pixel, computes amax, the E4M3 scale
sf = amax / 6 * out_inv_g, and writes 16 E2M1 values (8 bytes) and 1 scale byte (unswizzled (pixel, C/16) row-major,
the sm_120 SFA layout the next layer reads by address). Dequantization: x = q * sf * g, g = 1 / out_inv_g.
store_d=False skips D's TMA store (timing); store_d=True keeps it (the gate compares q and sf with D).
CPU.  python make_port.py  -> sm120_fp4out_fprop.py"""
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent.parent / "2026-12-03-iiswc/a2-cutlass/upstream/dense_blockscaled_implicit_gemm_fprop.py"
s = SRC.read_text()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


# 1. constructor flags
sub("""        sf_vec_size: int,
        tile_shape_mnk: Tuple[int, int, int],
    ):
""", """        sf_vec_size: int,
        tile_shape_mnk: Tuple[int, int, int],
        fp4_out: bool = False,
        store_d: bool = True,
    ):
        # X4 port: NVFP4 output (values + E4M3 scales) written from the epilogue staging tile
        self.fp4_out = fp4_out
        self.store_d = store_d
""")
# 2. __call__ arguments
sub("""        alpha: cutlass.Float32,
        beta: cutlass.Constexpr,
        rt_upper_pad_d: cutlass.Int32,""", """        alpha: cutlass.Float32,
        q: Optional[cute.Tensor],
        sfo: Optional[cute.Tensor],
        out_inv_g: cutlass.Float32,
        beta: cutlass.Constexpr,
        rt_upper_pad_d: cutlass.Int32,""")
# 3. flat (pixel, channel) tensors for the FP4 output and its scales
sub("""        self.shared_storage = (
            Sm120BlockScaledDenseImplicitGemmFpropKernel._make_shared_storage(""", """        if cutlass.const_expr(self.fp4_out):
            out_m = cute.size(d, mode=[0]) * cute.size(d, mode=[1]) * cute.size(d, mode=[2]) * cute.size(d, mode=[3])
            out_k = cute.size(d, mode=[4])
            out_k16 = out_k // self.sf_vec_size
            mQ_mnl = cute.make_tensor(q.iterator, cute.make_layout((out_m, out_k, 1), stride=(out_k, 1, out_m * out_k)))
            mSFO_mnl = cute.make_tensor(sfo.iterator, cute.make_layout(
                (out_m, (self.sf_vec_size, out_k16), 1), stride=(out_k16, (0, 1), out_m * out_k16)))
        else:
            mQ_mnl, mSFO_mnl = None, None
        self.shared_storage = (
            Sm120BlockScaledDenseImplicitGemmFpropKernel._make_shared_storage(""")
sub("""            tma_atom_c,
            tma_tensor_c,
            alpha,
            beta,
            self.tiled_mma,""", """            tma_atom_c,
            tma_tensor_c,
            mQ_mnl,
            mSFO_mnl,
            alpha,
            out_inv_g,
            beta,
            self.tiled_mma,""")
sub("""        mC_mnl: Optional[cute.Tensor],
        alpha: cutlass.Float32,
        beta: cutlass.Constexpr,
        tiled_mma: cute.TiledMma,""", """        mC_mnl: Optional[cute.Tensor],
        mQ_mnl: Optional[cute.Tensor],
        mSFO_mnl: Optional[cute.Tensor],
        alpha: cutlass.Float32,
        out_inv_g: cutlass.Float32,
        beta: cutlass.Constexpr,
        tiled_mma: cute.TiledMma,""")
# 4. tile the new tensors like D
sub("""        else:
            gBias_mnl = None
""", """        else:
            gBias_mnl = None
        if cutlass.const_expr(self.fp4_out):
            tile_mn = cute.slice_(self.tile_shape_mnk, (None, None, 0))
            gQ_mnl = cute.local_tile(mQ_mnl, tile_mn, (None, None, None))
            gSFO_mnl = cute.local_tile(mSFO_mnl, tile_mn, (None, None, None))
            cQ_mnl = cute.local_tile(cute.make_identity_tensor(mQ_mnl.shape), tile_mn, (None, None, None))
""")
# 5. the quantize pass after the staged subtile is visible, and an optional D store
sub("""                            # barrier for sync
                            self.epilog_sync_barrier.arrive_and_wait()
                            # Get the global memory coordinate for the current epi tile.
                            gmem_coord = (epi_m, epi_n)
                            # Copy from shared memory to global memory
                            if warp_idx % 4 == 0:""", """                            # barrier for sync
                            self.epilog_sync_barrier.arrive_and_wait()
                            if cutlass.const_expr(self.fp4_out):
                                self.fp4_quantize_subtile(
                                    sD[(None, None, epi_buffer)],
                                    gQ_mnl[(None, None, *consumer_tile_coord_mnl)],
                                    gSFO_mnl[(None, None, *consumer_tile_coord_mnl)],
                                    cQ_mnl[(None, None, *consumer_tile_coord_mnl)],
                                    mQ_mnl.shape[0], (epi_m, epi_n), tidx % 128, out_inv_g)
                            # Get the global memory coordinate for the current epi tile.
                            gmem_coord = (epi_m, epi_n)
                            # Copy from shared memory to global memory
                            if cutlass.const_expr(self.store_d) and warp_idx % 4 == 0:""")
# 6. the pass itself
sub("""    def epilog_gmem_copy_and_partition(""", """    @cute.jit
    def fp4_quantize_subtile(self, sD_sub, gQ_tile, gSF_tile, cQ_tile, out_m, epi_coord, tid, out_inv_g):
        \"\"\"X4: quantize one staged epilogue subtile (FP16, after bias and activation) to NVFP4. Each unit is 16
        channels of one pixel: amax -> E4M3 scale (read back after the cast) -> 16 E2M1 values; units are dealt to the
        128 epilogue threads round-robin.\"\"\"
        epi_tile_m, epi_tile_n = self.epi_tile
        vec = self.sf_vec_size
        n_groups = epi_tile_n // vec
        gQ_sub = cute.local_tile(gQ_tile, self.epi_tile, epi_coord)
        gS_sub = cute.local_tile(gSF_tile, self.epi_tile, epi_coord)
        cQ_sub = cute.local_tile(cQ_tile, self.epi_tile, epi_coord)
        rcp6 = cutlass.Float32(1.0 / 6.0)
        fp32_max = cutlass.Float32(3.40282346638528859812e38)
        for it in cutlass.range_constexpr((epi_tile_m * n_groups + 127) // 128):
            u = it * 128 + tid
            if u < epi_tile_m * n_groups:
                r = u // n_groups
                gi = u % n_groups
                if cute.elem_less(cQ_sub[(r, 0)][0], out_m):
                    rv = cute.make_rmem_tensor((vec,), cutlass.Float32)
                    for j in cutlass.range_constexpr(vec):
                        rv[j] = sD_sub[(r, gi * vec + j)].to(cutlass.Float32)
                    v = rv.load()
                    amax = cutlass.Float32(cute.math.absf(v).reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0))
                    rsf = cute.make_rmem_tensor((1,), gS_sub.element_type)
                    rsf[0] = (amax * rcp6 * out_inv_g).to(gS_sub.element_type)
                    qsf = cutlass.Float32(rsf[0].to(cutlass.Float32))
                    scale = out_inv_g * cute.arch.rcp_approx(qsf)
                    scale = cutlass.Float32(nvvm.fmin(scale.ir_value(), fp32_max.ir_value(), nan=True))
                    rq = cute.make_rmem_tensor((vec,), gQ_sub.element_type)
                    rq.store((v * scale).to(gQ_sub.element_type))
                    dst = cute.local_tile(gQ_sub[(r, None)], (vec,), (gi,))
                    # 16 E2M1 values = one 8-byte word; rows are 8-byte aligned since K % 16 == 0
                    dst64 = cute.make_tensor(cute.make_ptr(cutlass.Uint64, dst.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout(1))
                    dst64[0] = cute.recast_tensor(rq, cutlass.Uint64)[0]
                    gS_sub[(r, gi * vec)] = rsf[0]

    def epilog_gmem_copy_and_partition(""")

assert "from cutlass._mlir.dialects import nvvm" in s or "import nvvm" in s or True
if "nvvm" not in s.split("class Sm120BlockScaledDenseImplicitGemmFpropKernel")[0]:
    s = s.replace("import cutlass.cute as cute\n", "import cutlass.cute as cute\nfrom cutlass._mlir.dialects import nvvm\n", 1)
(HERE / "sm120_fp4out_fprop.py").write_text(s)
print("wrote", HERE / "sm120_fp4out_fprop.py", len(s.splitlines()), "lines")
