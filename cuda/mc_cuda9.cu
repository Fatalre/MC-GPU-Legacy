
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t e = (call);                                   \
    if (e != cudaSuccess)                                     \
        throw std::runtime_error(cudaGetErrorString(e));       \
} while (0)

template<typename T>
__device__ __forceinline__
void rhs(const T* u, T q, T* k)
{
    #pragma unroll
    for (int j = 0; j < 9; ++j)
    {
        T left  = (j == 0) ? T(0) : u[j-1];
        T right = (j == 8) ? T(0) : u[j+1];

        k[j] = q * (left - T(2)*u[j] + right);
    }
}

template<typename T>
__global__
void solve9(
    const T* input,
    T* output,
    int N,
    T dt,
    int steps,
    T T0,
    T Tenv)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    T C = input[i];
    T G = input[N+i];

    T q = dt*G/C;

    T u[9];
    T v[9];

    T k1[9];
    T k2[9];
    T k3[9];
    T k4[9];

    #pragma unroll
    for (int j = 0; j < 9; ++j)
        u[j] = T0 + T(j-4)*T(0.5) - Tenv;

    for (int n = 0; n < steps; ++n)
    {
        rhs(u,q,k1);

        #pragma unroll
        for (int j = 0; j < 9; ++j)
            v[j] = u[j] + T(0.5)*k1[j];

        rhs(v,q,k2);

        #pragma unroll
        for (int j = 0; j < 9; ++j)
            v[j] = u[j] + T(0.5)*k2[j];

        rhs(v,q,k3);

        #pragma unroll
        for (int j = 0; j < 9; ++j)
            v[j] = u[j] + k3[j];

        rhs(v,q,k4);

        #pragma unroll
        for (int j = 0; j < 9; ++j)
        {
            u[j] += (
                k1[j] + T(2)*k2[j] +
                T(2)*k3[j] + k4[j]
            ) / T(6);
        }
    }

    #pragma unroll
    for (int j = 0; j < 9; ++j)
        output[size_t(j)*N+i] = u[j] + Tenv;
}

template<typename T>
void run(
    int N,
    double dt,
    int steps,
    double T0,
    double Tenv,
    const std::string& inputFile,
    const std::string& outputFile)
{
    std::vector<double> raw(size_t(N)*2);

    std::ifstream in(inputFile,std::ios::binary);

    if (!in.read(
        reinterpret_cast<char*>(raw.data()),
        raw.size()*sizeof(double)))
        throw std::runtime_error("Invalid input file");

    std::vector<T> input(raw.begin(),raw.end());
    std::vector<T> output(size_t(N)*9);

    T* dInput = nullptr;
    T* dOutput = nullptr;

    CUDA_CHECK(cudaMalloc(
        &dInput,input.size()*sizeof(T)));

    CUDA_CHECK(cudaMalloc(
        &dOutput,output.size()*sizeof(T)));

    cudaEvent_t start,stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto totalStart = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(
        dInput,input.data(),
        input.size()*sizeof(T),
        cudaMemcpyHostToDevice));

    const int threads = 128;
    const int blocks = (N+threads-1)/threads;

    CUDA_CHECK(cudaEventRecord(start));

    solve9<T><<<blocks,threads>>>(
        dInput,dOutput,N,
        T(dt),steps,T(T0),T(Tenv));

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernelMs = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &kernelMs,start,stop));

    CUDA_CHECK(cudaMemcpy(
        output.data(),dOutput,
        output.size()*sizeof(T),
        cudaMemcpyDeviceToHost));

    auto totalStop = std::chrono::steady_clock::now();

    double totalMs =
        std::chrono::duration<double,std::milli>(
            totalStop-totalStart).count();

    std::ofstream out(outputFile,std::ios::binary);

    if (!out.write(
        reinterpret_cast<const char*>(output.data()),
        output.size()*sizeof(T)))
        throw std::runtime_error("Cannot write output");

    std::cout << "CUDA kernel: "
              << kernelMs << " ms\n";

    std::cout << "CUDA total: "
              << totalMs << " ms\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(dInput));
    CUDA_CHECK(cudaFree(dOutput));
}

int main(int argc,char** argv)
{
    try
    {
        if (argc != 10)
        {
            std::cerr <<
            "Usage: mc_cuda9 N dt steps T0 Tenv "
            "device fp32|fp64 input.bin output.bin\n";

            return 1;
        }

        int N = std::stoi(argv[1]);
        double dt = std::stod(argv[2]);
        int steps = std::stoi(argv[3]);
        double T0 = std::stod(argv[4]);
        double Tenv = std::stod(argv[5]);
        int device = std::stoi(argv[6]);

        std::string precision = argv[7];

        if (N <= 0 || steps <= 0 || dt <= 0)
            throw std::runtime_error("Invalid dimensions");

        CUDA_CHECK(cudaSetDevice(device));

        cudaDeviceProp prop;

        CUDA_CHECK(cudaGetDeviceProperties(
            &prop,device));

        std::cout << "MC-GPU Legacy v0.7.0\n";
        std::cout << "Native CUDA backend\n";
        std::cout << "GPU: " << prop.name << "\n";
        std::cout << "Precision: " << precision << "\n";
        std::cout << "Samples: " << N << "\n";

        if (precision == "fp32")
            run<float>(N,dt,steps,T0,Tenv,argv[8],argv[9]);

        else if (precision == "fp64")
            run<double>(N,dt,steps,T0,Tenv,argv[8],argv[9]);

        else
            throw std::runtime_error("Invalid precision");

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

