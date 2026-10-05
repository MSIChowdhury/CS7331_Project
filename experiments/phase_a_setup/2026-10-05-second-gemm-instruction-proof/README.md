# Native instruction capture

The first profiler invocation escaped the NVTX trailing range delimiter, so it captured zero kernels. Its metadata/log are retained in ignored cache and are not instruction proof. The corrected invocation uses an unescaped push/pop delimiter and starts profiling only after ten production warmups.

An all-kernel capture was stopped after profiling auxiliary conversions. Its partial report/log are retained in cache and not accepted as weighted-arithmetic evidence. The final capture additionally filters conv_kernel/gemm/xmma kernels; missing weighted launches cause review failure rather than assumed coverage.

Accepted final proof: proof.json and native_instructions.txt cover 12 sparse and 12 dense weighted kernels in the first report plus both deconvolution Kernel2 GEMMs in a second scoped report. Both use the same frozen training identity and ten production warmups. Every operator has positive PC-correlated signed S8/S8 MMA execution. GEMM .SAT is recorded and its integer dot bound cannot reach INT32 saturation.

Raw CLI CSV embeds unescaped quotes from nested TensorRT NVTX JSON and is not used for counter parsing. The final summarizer uses the installed [Nsight Python Report Interface](https://docs.nvidia.com/nsight-compute/PythonReportInterface/index.html), correlating inst_executed instances/program counters with sass_by_pc and the default-domain NVTX identities. Profiler binaries/raw disassembly remain hashed, local, ignored cache artifacts; the filtered executed instruction evidence is committed. No profiler latency is reported as study performance.
