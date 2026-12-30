# MC-GPU Legacy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25807080.svg)](https://doi.org/10.5281/zenodo.25807080)

GPU-accelerated Monte Carlo engine for scientific
computing and uncertainty quantification on legacy
NVIDIA CUDA architectures.

Version: 1.2.0 (stable release)

## Features

- CPU and MATLAB GPU backends
- Single-GPU and Multi-GPU execution
- Standalone native CUDA C++ benchmark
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
- Reproducible ordinary Monte Carlo sampling
- Randomized Latin hypercube sampling
- Scrambled Sobol quasi-Monte Carlo sampling
- Bounded and truncated marginal distributions
- Gaussian copula correlation
- Mean, quantile and exceedance uncertainty estimation
- Scientific report export and convergence visualization
- Pearson and Spearman correlation screening
- Partial rank correlation coefficients (PRCC)
- Morris elementary effects
- First-order and total-order Sobol sensitivity indices
- Replicate-based sensitivity estimator uncertainty
- Analytical convergence and empirical coverage verification
- Checkpoint-enabled greenhouse global sensitivity analysis
- Scientific sensitivity figures and structured reports

## Tested environment

- Ubuntu 26.04.1 LTS
- MATLAB R2025b
- Parallel Computing Toolbox
- Statistics and Machine Learning Toolbox
- CUDA Toolkit 12.4
- GCC 13
- NVIDIA Driver 580.196.11
- AMD Ryzen 7 5700X
- NVIDIA Quadro M6000 12 GB
- NVIDIA Quadro M4000 8 GB

## Build

Run:

    mkdir -p results checkpoints
    ./build_cuda.sh

## MATLAB interface

Add the matlab directory to the MATLAB path. For scripts that assume the current working directory, run from matlab/. CPU-only execution does not require the CUDA build.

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

The synthetic benchmark above uses a simplified thermal model.

Each new scientific model requires independent
verification, validation and numerical precision tests.

GPU kernels must be compatible with the selected
backend. Arbitrary MATLAB code is not automatically
converted to GPU code.

Automatic backend selection uses pilot measurements
and estimated execution time.

Checkpoint recovery has passed simulated interruption and external SIGKILL recovery tests.
Actual power-loss recovery requires further testing.

## Documentation

- [Installation](docs/installation.md)
- [Quick start](docs/quickstart.md)
- [MATLAB API reference](docs/api_reference.md)
- [Model development](docs/model_development.md)
- [Numerical verification](docs/numerical_verification.md)
- [Performance benchmarks](docs/benchmarks.md)
- [Checkpoint recovery](docs/checkpoint_recovery.md)
- [Research reproducibility and release checklist](docs/reproducibility.md)
- [Changelog](CHANGELOG.md) and [contribution guidelines](CONTRIBUTING.md)

## License and citation

Source code is distributed under [BSD-3-Clause](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata. Archived release identifier: [10.5281/zenodo.25807080](https://doi.org/10.5281/zenodo.25807080).

## Research applications

- Thermal energy storage
- Phase change materials
- Grey-box thermal modeling
- Monte Carlo uncertainty quantification
- Verification, validation and uncertainty quantification


## Release verification

[Release candidate 2 verification](docs/release_verification_rc2.md)

## Verified greenhouse application

MC-GPU Legacy includes a nine-state greenhouse thermal
model application with conditional Monte Carlo uncertainty
quantification and validated FP64 checkpoint recovery.

See:

- [Release verification](docs/release_verification_v100.md)
- [API reference](docs/api_reference.md)
- [Greenhouse checkpoint verification](docs/greenhouse_checkpoint_verification.md)

Independent experimental validation remains a separate
scientific task.

## Sampling and statistical uncertainty

- [Sampling methods and uncertainty analysis](docs/sampling.md)
- [v1.1.0 release verification](docs/release_verification_v110.md)

## Global sensitivity analysis

Version 1.2.0 introduces a verified global sensitivity
analysis workflow, including correlation screening,
Morris elementary effects, variance-based Sobol indices
and replicate-based uncertainty estimation.

The greenhouse application demonstrates global
sensitivity analysis for 11 independent conditional
uncertainty groups and eight quantities of interest.

See:

- [Sensitivity analysis methods](docs/sensitivity.md)
- [Greenhouse sensitivity analysis](docs/greenhouse_sensitivity_v120.md)
- [v1.2.0 release verification](docs/release_verification_v120.md)

Standard Sobol indices require independent inputs.
Independent experimental greenhouse validation
remains a separate scientific task.
