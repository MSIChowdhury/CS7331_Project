# A2: CUTLASS 4.9.0 CuTe DSL on top of the pinned study image (CUTLASS 3.9.2 / TensorRT 10.9 stay untouched).
FROM bmq:sparse-int8
RUN pip install --no-cache-dir nvidia-cutlass-dsl==4.9.0 \
 && git clone --depth 1 --branch v4.9.0 --filter=blob:none --sparse https://github.com/NVIDIA/cutlass.git /opt/cutlass49 \
 && cd /opt/cutlass49 && git sparse-checkout set examples/python/CuTeDSL
ENV CUTE_EXAMPLES=/opt/cutlass49/examples/python/CuTeDSL
# The 4.9 conv helpers view FP4 storage as torch.float4_e2m1fn_x2 (and export it through DLPack; PyTorch 2.8 cannot). This image runs only the standalone
# CUTLASS baseline, so it may differ from the study image's PyTorch 2.7.1.
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
