// nvcc -std=c++17 -O2 -arch=sm_89 sweep.cu -lOpenCL -lmpfr -lgmp -o sweep
// ./sweep [MPFR bits] > samples.csv
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cuda_runtime.h>
#include "oracle.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

constexpr int N = 4096;
constexpr int ops = 4;
#ifdef RELAXED
constexpr const char* options = "-cl-std=CL3.0 -cl-fast-relaxed-math";
#else
constexpr const char* options = "-cl-std=CL3.0";
#endif

static void check(int status, int line) {
    if (status) {
        std::fprintf(stderr, "API status %d on line %d\n", status, line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)

const char* code = R"CLC(
#if __OPENCL_C_VERSION__ != 300
#error Expected OpenCL C 3.0
#endif
#ifdef DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double T;
#else
typedef float T;
#endif
kernel void run(global const T* input, global T* output) {
    size_t i = get_global_id(0);
    T x = input[i];
    output[i*4] = sinpi(x);
    output[i*4+1] = sin(x);
    output[i*4+2] = exp(x);
    output[i*4+3] = log(x);
}
)CLC";

template<class T>
void opencl(const std::vector<T>& input, std::vector<T>& output) {
    cl_platform_id p;
    cl_device_id d;
    CHECK(clGetPlatformIDs(1, &p, nullptr));
    CHECK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, nullptr));
    char label[256];
    for (auto key : {CL_DEVICE_NAME, CL_DRIVER_VERSION, CL_DEVICE_VERSION, CL_DEVICE_PROFILE}) {
        CHECK(clGetDeviceInfo(d, key, sizeof label, label, nullptr));
        std::fprintf(stderr, "%s ", label);
    }
    int err;
    auto ctx = clCreateContext(nullptr, 1, &d, nullptr, nullptr, &err); CHECK(err);
    auto q = clCreateCommandQueue(ctx, d, 0, &err); CHECK(err);
    auto pr = clCreateProgramWithSource(ctx, 1, &code, nullptr, &err); CHECK(err);
    std::snprintf(label, sizeof label, "%s%s", options, sizeof(T)==8 ? " -DDOUBLE" : "");
    std::fprintf(stderr, "%s\n", label);
    err = clBuildProgram(pr, 1, &d, label, nullptr, nullptr);
    if (err) {
        size_t size;
        CHECK(clGetProgramBuildInfo(pr,d,CL_PROGRAM_BUILD_LOG,0,nullptr,&size));
        std::vector<char> log(size);
        CHECK(clGetProgramBuildInfo(pr,d,CL_PROGRAM_BUILD_LOG,size,log.data(),nullptr));
        std::fprintf(stderr,"%s\n",log.data()); CHECK(err);
    }
    auto k = clCreateKernel(pr, "run", &err); CHECK(err);
    size_t n = input.size(), bytes = output.size()*sizeof(T);
    auto a = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                            n*sizeof(T), const_cast<T*>(input.data()), &err); CHECK(err);
    auto b = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, &err); CHECK(err);
    CHECK(clSetKernelArg(k, 0, sizeof(a), &a));
    CHECK(clSetKernelArg(k, 1, sizeof(b), &b));
    CHECK(clEnqueueNDRangeKernel(q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr));
    CHECK(clEnqueueReadBuffer(q, b, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr));
    CHECK(clReleaseMemObject(a)); CHECK(clReleaseMemObject(b)); CHECK(clReleaseKernel(k));
    CHECK(clReleaseProgram(pr)); CHECK(clReleaseCommandQueue(q)); CHECK(clReleaseContext(ctx));
}

template<class T>
__global__ void run(const T* in, T* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T x = in[i];
    if constexpr (sizeof(T)==4) {
        out[4*i] = sinpif(x); out[4*i+1] = sinf(x);
        out[4*i+2] = expf(x); out[4*i+3] = logf(x);
    } else {
        out[4*i] = sinpi(x); out[4*i+1] = sin(x);
        out[4*i+2] = exp(x); out[4*i+3] = log(x);
    }
}

template<class T>
void cuda_test(const std::vector<T>& in, std::vector<T>& out) {
    T *a, *b;
    int n = int(in.size());
    CHECK(cudaMalloc(&a, n*sizeof(T)));
    CHECK(cudaMalloc(&b, out.size()*sizeof(T)));
    CHECK(cudaMemcpy(a, in.data(), n*sizeof(T), cudaMemcpyHostToDevice));
    run<<<(n+127)/128,128>>>(a,b,n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out.data(), b, out.size()*sizeof(T), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(a)); CHECK(cudaFree(b));
}

// Nonzero, same-sign finite outputs in this sweep. One step per adjacent bit pattern.
template<class T>
uint64_t distance(T a, T b) {
    if (a==0 || b==0 || std::signbit(a)!=std::signbit(b)) throw std::domain_error("sign or zero");
    using U = std::conditional_t<sizeof(T)==4, uint32_t, uint64_t>;
    U u, v;
    std::memcpy(&u,&a,sizeof a); std::memcpy(&v,&b,sizeof b);
    return u>v ? u-v : v-u;
}

template<class T>
void sweep(Oracle& ref) {
    std::vector<T> x;
    for (int i=0; i<N; i++) x.push_back(T(0.5 + (2*i+1)*0x1p-14));
    if constexpr (sizeof(T)==8) {
        x.push_back(0x1.c1bc55adc7d41p-1);
        x.push_back(0x1.00000000004p+40);
    }
    std::vector<T> cl(x.size()*ops), cu(x.size()*ops);
    opencl(x,cl);
    cuda_test(x,cu);
    const char* names[]={"sinpi","sin","exp","log"};
    Oracle::Func f[]={mpfr_sinpi,mpfr_sin,mpfr_exp,mpfr_log};
    for (size_t i=0;i<x.size();i++) {
        for (int j=0;j<(i<N ? ops : 1);j++) {
            ref.evaluate(f[j],x[i]);
            T a=cl[ops*i+j], b=cu[ops*i+j];
            auto oc=ref.compare(a), nv=ref.compare(b);
            const char* group=i<N ? "grid" : (i==N ? "issue" : "large");
            std::printf("%s,%d,%s,%a,%a,%a,%a,%.17g,%.17g,%llu,%llu,%ld\n",group,
                int(sizeof(T)*8),names[j],double(x[i]),double(oc.rounded),double(a),double(b),
                oc.ulps,nv.ulps,(unsigned long long)distance(a,oc.rounded),
                (unsigned long long)distance(b,nv.rounded),
                Oracle::unit<T>(ref.lo));
        }
    }
}

int main(int argc, char** argv) {
    int prec = argc==2 ? std::atoi(argv[1]) : 256;
    if (prec<64 || prec>4096 || argc>2) return 2;
    Oracle ref(prec);
    cudaDeviceProp device{};
    CHECK(cudaGetDeviceProperties(&device,0));
    std::fprintf(stderr, "CUDA %s, MPFR %s at %d bits\n", device.name, mpfr_get_version(), prec);
    std::puts("group,bits,op,input,nearest,opencl,cuda,opencl_ulps,cuda_ulps,opencl_steps,cuda_steps,unit_exp2");
    sweep<float>(ref);
    sweep<double>(ref);
}
