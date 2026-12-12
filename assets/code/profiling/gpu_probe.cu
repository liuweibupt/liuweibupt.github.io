// nvcc -O3 -std=c++17 -lineinfo -arch=sm_89 gpu_probe.cu -o gpu_probe
// ./gpu_probe > gpu_results.csv       # timings, no profiler
// ./gpu_probe --profile              # one 256 KiB launch per chain count for ncu
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// Double both passes without changing the memory footprint for a sensitivity check.
#if defined(LONG_WINDOW) || defined(SEGMENTS)
constexpr unsigned loads = 8192;
#else
constexpr unsigned loads = 4096;
#endif
#ifdef SEGMENTS
constexpr unsigned segments = 8;
#else
constexpr unsigned segments = 1;
#endif
constexpr unsigned max_chains = 8;
struct alignas(64) Node { unsigned next; };
static_assert(sizeof(Node) == 64);
struct Heads { unsigned idx[max_chains]; };
struct Result { Heads heads; unsigned long long ticks[segments]; };

__device__ __forceinline__ unsigned follow(const Node* nodes, unsigned i) {
    unsigned next;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(next) : "l"(&nodes[i].next) : "memory");
    return next;
}

// Depend on the last value from every chain before reading the per-SM clock.
// The XOR of valid indices is always < 4096.
template<int C>
__device__ __forceinline__ unsigned long long timestamp(const Heads& h) {
    unsigned checksum = 0;
    #pragma unroll
    for (int i = 0; i < C; ++i) checksum ^= h.idx[i];
    unsigned long long t;
    asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, 4096; "
                 "mov.u64 %0, 0; @p mov.u64 %0, %%clock64; }"
                 : "=l"(t) : "r"(checksum) : "memory");
    return t;
}

// Eight loads per iteration in every variant. Interleave C segments of one ring.
template<int C, unsigned N>
__device__ __forceinline__ void traverse(const Node* nodes, Heads& h) {
    #pragma unroll 1
    for (unsigned i = 0; i < N / 8; ++i) {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            h.idx[k % C] = follow(nodes, h.idx[k % C]);
    }
}

template<int C>
__global__ void chase(const Node* nodes, Heads h, Result* out) {
    traverse<C, loads>(nodes, h);
    unsigned long long times[segments + 1];
    times[0] = timestamp<C>(h);
    #pragma unroll
    for (unsigned s = 0; s < segments; ++s) {
        traverse<C, loads / segments>(nodes, h);
        times[s + 1] = timestamp<C>(h);
    }
    #pragma unroll
    for (unsigned s = 0; s < segments; ++s)
        out->ticks[s] = times[s + 1] - times[s];
    #pragma unroll
    for (int i = 0; i < C; ++i) out->heads.idx[i] = h.idx[i];
}

int main(int argc, char** argv) {
    const bool profile = argc == 2 && std::strcmp(argv[1], "--profile") == 0;
    if (argc != 1 && !profile) return 2;
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, 0));
    int driver;
    check(cudaDriverGetVersion(&driver));
    std::fprintf(stderr, "%s, CC %d.%d, %d SMs, L2 %d KiB, memory %zu MiB, CUDA driver API %d\n",
                 p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1024,
                 p.totalGlobalMem >> 20, driver);
    Node* gpu;
    Result* output;
    check(cudaMalloc(&gpu, 4096 * sizeof(Node)));
    check(cudaMalloc(&output, sizeof(Result)));
    if (!profile) std::puts("working_set_kib,trial,position,chains,loads,cycles,cycles_per_load,segment");
    for (unsigned count : {512u, 4096u}) {
        if ((profile || segments > 1) && count != 4096) continue;
        std::vector<unsigned> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(20261212);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<Node> nodes(count);
        for (unsigned i = 0; i < count; ++i)
            nodes[order[i]].next = order[(i + 1) % count];
        check(cudaMemcpy(gpu, nodes.data(), count * sizeof(Node), cudaMemcpyHostToDevice));

        std::array<unsigned, 4> cases{1, 2, 4, 8};
        for (int trial = profile ? 1 : 0; trial <= (profile ? 1 : 31); ++trial) {
            if (!profile) std::shuffle(cases.begin(), cases.end(), rng);
            for (int pos = 0; pos < 4; ++pos) {
                const unsigned c = cases[pos];
                if (segments > 1 && c != 1) continue;
                Heads h{};
                for (unsigned j = 0; j < c; ++j)
                    h.idx[j] = order[(trial * 37 + j * (count / c)) % count];
                switch (c) {
                    case 1: chase<1><<<1,1>>>(gpu, h, output); break;
                    case 2: chase<2><<<1,1>>>(gpu, h, output); break;
                    case 4: chase<4><<<1,1>>>(gpu, h, output); break;
                    case 8: chase<8><<<1,1>>>(gpu, h, output); break;
                }
                check(cudaGetLastError());
                Result r{};
                check(cudaMemcpy(&r, output, sizeof(r), cudaMemcpyDeviceToHost));
                for (unsigned j = 0; j < c; ++j) {
                    const unsigned first = trial * 37 + j * (count / c);
                    const unsigned expected = order[(first + 2 * loads / c) % count];
                    if (expected != r.heads.idx[j]) {
                        std::fprintf(stderr, "Verification failed for %u chains, trial %d\n", c, trial);
                        return 4;
                    }
                }
                for (unsigned s = 0; s < segments; ++s) {
                    if (!r.ticks[s]) return 3;
                    if (trial && !profile)
                        std::printf("%u,%d,%d,%u,%u,%llu,%.6f,%u\n", count / 16, trial,
                            segments > 1 ? 1 : pos + 1, c, loads / segments, r.ticks[s],
                            double(r.ticks[s]) / (loads / segments), s + 1);
                }
            }
        }
    }
    check(cudaFree(output));
    check(cudaFree(gpu));
}
