// Signed W4A4 feasibility on the project's RTX 5080, not a detector backend.
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e));return 2;} } while(0)
__global__ void signed_int4_probe(int* output, uint32_t packed_a) {
    int d0,d1,d2,d3;
    uint32_t b=0x11111111u;
#ifdef BMQ_SMALL_MMA
    asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 "
        "{%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0),"=r"(d1) : "r"(packed_a),"r"(b),"r"(0));
    d2=d0;d3=d1;
#else
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32.satfinite "
        "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%6,%6,%6,%6};\n"
        : "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3)
        : "r"(packed_a),"r"(b),"r"(0));
#endif
    int lane=threadIdx.x;
    output[4*lane]=d0;output[4*lane+1]=d1;output[4*lane+2]=d2;output[4*lane+3]=d3;
}
int main(){
#ifdef BMQ_SMALL_MMA
    constexpr int dot=32;
#else
    constexpr int dot=64;
#endif
    cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p,0));
    if(p.major!=12||p.minor!=0){std::fprintf(stderr,"SM120 required\n");return 2;}
    int* buffer;CHECK(cudaMalloc(&buffer,128*sizeof(int)));
    for(int i=0;i<10;++i) signed_int4_probe<<<1,32>>>(buffer,0x11111111u);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaProfilerStart());
    signed_int4_probe<<<1,32>>>(buffer,0x11111111u);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaProfilerStop());
    std::vector<int> values(128);
    CHECK(cudaMemcpy(values.data(),buffer,128*sizeof(int),cudaMemcpyDeviceToHost));
    for(int x:values)if(x!=dot){std::fprintf(stderr,"Wrong positive result %d\n",x);return 2;}
    signed_int4_probe<<<1,32>>>(buffer,0xffffffffu);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(values.data(),buffer,128*sizeof(int),cudaMemcpyDeviceToHost));
    for(int x:values)if(x!=-dot){std::fprintf(stderr,"Wrong signed result %d\n",x);return 2;}
    CHECK(cudaFree(buffer));
    std::printf("passed: SM120 signed S4/S4 operands, INT32 accumulator, 128 positive and 128 negative outputs\n");
    return 0;
}
