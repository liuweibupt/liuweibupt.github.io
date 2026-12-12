// Linux, GCC 13.3, one thread. Choose an allowed logical CPU (40 in this run).
// g++ -std=c++17 -O3 -march=native cpu_probe.cpp -o cpu_probe
// ./cpu_probe 40 > cpu_results.csv
// CSV contains every trial. Quartiles go to stderr. No system settings change.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <linux/perf_event.h>
#include <numeric>
#include <random>
#include <sched.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vector>

struct alignas(64) Node { Node *volatile next; };
static_assert(sizeof(Node) == 64);

constexpr unsigned hops = 1u << 21;
constexpr unsigned trials = 13;

__attribute__((noinline)) Node *walk(Node *p) {
    // One address dependency per hop. Amortize the loop back edge.
    #pragma GCC unroll 16
    for (unsigned i = 0; i < hops; ++i) p = p->next;
    return p;
}

static uint64_t now_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) std::abort();
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

// Collect only the calling thread's user-space events. The group includes
// both clock reads, but excludes allocation, shuffling and correctness checks.
static int event(unsigned config, int group) {
    perf_event_attr attr{};
    attr.size = sizeof(attr);
    attr.type = PERF_TYPE_HARDWARE;
    attr.config = config;
    attr.disabled = group == -1;
    attr.exclude_kernel = attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
                       PERF_FORMAT_TOTAL_TIME_RUNNING;
    return syscall(SYS_perf_event_open, &attr, 0, -1, group, 0);
}

int main(int argc, char **argv) {
    const int cpu = argc == 2 ? std::stoi(argv[1]) : sched_getcpu();
    if (cpu < 0 || cpu >= CPU_SETSIZE) return 1;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask)) {
        std::perror("sched_setaffinity");
        return 1;
    }

    std::puts("working_set_kib,trial,hops,elapsed_ns,cycles_user,instructions_user,"
              "ns_per_hop,cycles_per_hop,instructions_per_hop,ipc");
    for (unsigned kib : {32u, 512u, 8192u, 131072u}) {
        const unsigned n = kib * 1024u / sizeof(Node);
        std::vector<Node> nodes(n);
        std::vector<unsigned> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::mt19937 rng(42);
        std::shuffle(order.begin(), order.end(), rng);
        for (unsigned i = 0; i < n; ++i)
            nodes[order[i]].next = &nodes[order[(i + 1) % n]];

        Node *start = &nodes[order.front()], *p = start;
        for (unsigned i : order) {
            if (p != &nodes[i]) return 2;
            p = p->next;
        }
        if (p != start || hops % n != 0) return 2;
        for (int i = 0; i < 2; ++i)
            if (walk(start) != start) return 2;

        std::vector<double> times;
        for (unsigned trial = 1; trial <= trials; ++trial) {
            const int cycles = event(PERF_COUNT_HW_CPU_CYCLES, -1);
            const int insns = cycles < 0 ? -1 : event(PERF_COUNT_HW_INSTRUCTIONS, cycles);
            const bool enabled = insns >= 0 && !ioctl(cycles, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
            const uint64_t t0 = now_ns();
            p = walk(start);
            const uint64_t dt = now_ns() - t0;
            struct { uint64_t nr, enabled_ns, running_ns, cyc, ins; } counts{};
            const bool valid = enabled && !ioctl(cycles, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP)
                && read(cycles, &counts, sizeof(counts)) == sizeof(counts)
                && counts.nr == 2 && counts.enabled_ns == counts.running_ns && counts.cyc > 0;
            if (insns >= 0) close(insns);
            if (cycles >= 0) close(cycles);
            if (p != start || sched_getcpu() != cpu || !dt) return 2;

            const double time = double(dt) / hops;
            times.push_back(time);
            std::printf("%u,%u,%u,%llu,", kib, trial, hops, (unsigned long long)dt);
            if (valid) {
                std::printf("%llu,%llu,%.6f,%.6f,%.6f,%.6f\n",
                    (unsigned long long)counts.cyc, (unsigned long long)counts.ins,
                    time, double(counts.cyc)/hops, double(counts.ins)/hops,
                    double(counts.ins)/counts.cyc);
            } else {
                // No permission, unsupported PMU or multiplexing. Leave PMU columns blank.
                std::printf(",,%.6f,,,\n", time);
            }
        }
        std::sort(times.begin(), times.end());
        std::fprintf(stderr, "CPU %d, %u KiB, ns/hop Q1=%.3f median=%.3f Q3=%.3f\n",
            cpu, kib, times[3], times[6], times[9]);
    }
}
