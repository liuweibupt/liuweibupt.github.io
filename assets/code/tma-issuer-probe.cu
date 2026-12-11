// Disassembly-only probe for the TMA blog post. Compile to a cubin; do not launch.
// The four entry points isolate issue predicates. They omit tensor-map setup,
// mbarrier initialization and completion waiting by design.
//
// nvcc -std=c++17 -O3 -arch=sm_90 -cubin -Xptxas=-v tma-issuer-probe.cu -o probe.cubin
// cuobjdump --dump-sass probe.cubin
extern __shared__ __align__(128) unsigned char storage[];

__device__ __forceinline__ bool elect_one() {
    unsigned selected;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; "
                 "selp.u32 %0, 1, 0, p; }" : "=r"(selected));
    return selected != 0;
}

__device__ __forceinline__ unsigned lane_id() {
    unsigned id;
    asm("mov.u32 %0, %%laneid;" : "=r"(id));
    return id;
}

__device__ __forceinline__ void issue(const void *map, int x) {
    unsigned dst = __cvta_generic_to_shared(storage);
    unsigned bar = __cvta_generic_to_shared(storage + 256);
    asm volatile(
        "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2}], [%3];"
        :: "r"(dst), "l"(map), "r"(x), "r"(bar) : "memory");
}

// Keep the same parameter layout in all four entry points.
extern "C" __global__ void elected_lane(const void *map, const int *, int x) {
    if (elect_one()) {
        issue(map, x);
    }
}

extern "C" __global__ void physical_lane_zero(const void *map, const int *, int x) {
    if (lane_id() == 0) {
        issue(map, x);
    }
}

extern "C" __global__ void thread_x_multiple_of_32(const void *map, const int *, int x) {
    if ((threadIdx.x & 31) == 0) {
        issue(map, x);
    }
}

extern "C" __global__ void per_thread_flag(const void *map, const int *flags_by_x, int x) {
    if (flags_by_x[threadIdx.x] != 0) {
        issue(map, x);
    }
}
