# MC-GPU Legacy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25907421.svg)](https://doi.org/10.5281/zenodo.25907421)

Previous release archive: [10.5281/zenodo.25807080](https://doi.org/10.5281/zenodo.25807080).

GPU-accelerated Monte Carlo engine for scientific
computing and uncertainty quantification on legacy
NVIDIA CUDA architectures.

Version: 1.3.0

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
- Reusable process-based parallel pools
- Calibrated dual-GPU load balancing
- Profile-based automatic backend selection
- Experimentally optimized batch and CUDA block sizes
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
- auto

## Demonstration

Run from the matlab directory:

    demo_study_v09

## Benchmark results — v1.3.0

Nine-state thermal RK4 benchmark, 1,440 integration steps
per realization, 1,000,000 samples, FP64.

Median of three timed calls following warm-up.

| Backend | Wall time (s) | Speedup vs CPU |
|---|---:|---:|
| MATLAB CPU | 62.549 | 1.00 |
| Quadro M6000 PTX-FMA | 3.9975 | 15.65 |
| M6000 + M4000 PTX-FMA | 3.2223 | 19.41 |
| Automatic backend, active pool | 3.2215 | 19.42 |

The active-pool automatic configuration achieved 310,410
realizations per second and approximately 4.47x acceleration
relative to the frozen v1.2.0 dual-GPU baseline.

Maximum observed FP64 difference: 1.421085471520e-14 K.

Pool startup is excluded from the warm multi-GPU measurements
and was measured separately at 7.911076 s.

See [v1.3.0 release verification](docs/release_verification_v130.md).

## Limitations

The synthetic benchmark above uses a simplified thermal model.

Each new scientific model requires independent
verification, validation and numerical precision tests.

GPU kernels must be compatible with the selected
backend. Arbitrary MATLAB code is not automatically
converted to GPU code.

The mc_autoplan interface uses pilot measurements.
The new backend='auto' interface uses a previously calibrated
hardware and model profile. It does not initiate a parallel
pool automatically and does not support automatic backend
selection for checkpoint-enabled jobs.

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

Source code is distributed under [BSD-3-Clause](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata. Current release DOI: [10.5281/zenodo.25907421](https://doi.org/10.5281/zenodo.25907421).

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

## Performance engineering in v1.3.0

- [Release verification](docs/release_verification_v130.md)
- [MATLAB API reference](docs/api_reference.md)
- [Performance benchmarks](docs/benchmarks.md)
