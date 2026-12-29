# MC-GPU Legacy

GPU-accelerated Monte Carlo engine for scientific
computing and uncertainty quantification on legacy
NVIDIA CUDA architectures.

Version: 1.0.0-rc1

## Features

- CPU and MATLAB GPU backends
- Single-GPU and Multi-GPU execution
- Native CUDA C++ backend
- Direct CUDA PTX integration
- NVIDIA Maxwell SM 5.2 support
- FP32 and FP64 computation
- Strict and FMA-optimized kernels
- Block-based execution
- SHA-256 checkpoint validation
- Checkpoint recovery
- Automatic backend calibration
- Monte Carlo convergence analysis
- Double-precision statistical postprocessing

## Tested environment

- Ubuntu 26.04.1 LTS
- MATLAB R2025b
- Parallel Computing Toolbox
- CUDA Toolkit 12.4
- GCC 13
- NVIDIA Driver 580.196.11
- AMD Ryzen 7 5700X
- NVIDIA Quadro M6000 12 GB
- NVIDIA Quadro M4000 8 GB

## Build

Run:

    ./build_cuda.sh

## MATLAB interface

Add the matlab directory to the MATLAB path.

Main functions:

- mc_run
- mc_autoplan
- mc_checkpoint
- mc_convergence
- model_rk4nine

## Available backends

- cpu
- gpu
- multigpu
- ptx
- multiptx

## Demonstration

Run from the matlab directory:

    demo_study_v09

## Benchmark results

Nine-state thermal ODE benchmark,
1,000,000 Monte Carlo samples,
1,440 RK4 integration steps per realization.

CPU FP64: approximately 114.64 seconds.

MATLAB Multi-GPU FP64:
approximately 3.44 seconds.

Observed FP64 speedup:
approximately 33.34x.

MATLAB M6000 FP32:
approximately 0.164 seconds.

FP32 and FP64 timings must not be
interpreted as equal-precision comparisons.

## Limitations

The benchmark is a simplified thermal model.

Each new scientific model requires independent
verification, validation and numerical precision tests.

GPU kernels must be compatible with the selected
backend. Arbitrary MATLAB code is not automatically
converted to GPU code.

Automatic backend selection uses pilot measurements
and estimated execution time.

Checkpoint recovery has passed simulated interruption
tests. Actual power-loss recovery requires further testing.

## Research applications

- Thermal energy storage
- Phase change materials
- Grey-box thermal modeling
- Monte Carlo uncertainty quantification
- Verification, validation and uncertainty quantification

