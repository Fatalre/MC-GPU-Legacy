#include <cuda_runtime.h>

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
__device__ __forceinline__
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


extern "C" __global__
void mc_solve9_fp32(
    const float* input,
    float* output,
    int N,
    float dt,
    int steps,
    float T0,
    float Tenv)
{
    solve9<float>(
        input,output,N,dt,steps,T0,Tenv);
}

extern "C" __global__
void mc_solve9_fp64(
    const double* input,
    double* output,
    int N,
    double dt,
    int steps,
    double T0,
    double Tenv)
{
    solve9<double>(
        input,output,N,dt,steps,T0,Tenv);
}
