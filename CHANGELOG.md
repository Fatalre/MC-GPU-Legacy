# Changelog

## v1.1.0 (2026-12-30)

Sampling and statistical uncertainty analysis release.

### Sampling

- Reproducible ordinary Monte Carlo.
- Randomized Latin hypercube sampling.
- Scrambled Sobol quasi-Monte Carlo.
- Uniform, normal, lognormal and triangular distributions.
- Truncated normal and lognormal distributions.
- Gaussian copula transformations.
- Parameter bounds and random-stream isolation.

### Statistical uncertainty

- Mean uncertainty estimation.
- Quantile confidence intervals.
- Exceedance probability estimation.
- Independent randomized replicate analysis.
- Conservative and approximate uncertainty intervals.
- Explicit detection of unavailable or unbounded intervals.

### Scientific visualization

- Empirical cumulative distribution functions.
- Quantile and exceedance uncertainty figures.
- Equal-budget sampling convergence figures.
- CSV, MAT, PDF, PNG and FIG export.

### Verification

- Five analytical test functions.
- Four sample sizes and 32 seeded replicates.
- Clean compilation of seven Maxwell CUDA artifacts.
- All 23 final regression commands passed.
- Exact reproduction of 46 statistical MAT fields.
- Byte-for-byte identical nine statistical CSV reports.
- Verified compatibility with the unchanged v1.0.0
  numerical source files.

### Limitations

- Approximate confidence intervals do not guarantee
  nominal coverage for all applications.
- Conservative intervals may be wide or unbounded.
- Independent experimental greenhouse validation
  remains a separate scientific task.
- Physical power-loss checkpoint recovery remains untested.

DOI: https://doi.org/10.5281/zenodo.25795494

## v1.0.0 (2026-12-30)

First stable research-oriented release.

### Scientific application

- Nine-state greenhouse thermal model.
- Physically constrained PCM and thermal storage parameters.
- Conditional uncertainty quantification with 11 input groups.
- Eight quantities of interest.
- Verified FP64 RK4 integration with a 2.5 s timestep.

### Numerical verification

- 26 deterministic parameter scenarios.
- 104 successful GPU QoI verification cases.
- Three independent Monte Carlo ensembles of 10,000 realizations.
- Exact numerical reproducibility of all 30,000 realizations after a clean build.
- Statistical convergence confirmed from 5,000 realizations per seed.

### Performance

- CUDA PTX strict and FMA kernels for NVIDIA Maxwell SM 5.2.
- Single-GPU and heterogeneous Multi-GPU execution.
- Measured M6000 workflow speedup of 19.829x relative to eight CPU workers at 520 realizations.
- Equal-precision FP64 benchmark documentation.

### Reliability

- SHA-256 checkpoint integrity verification.
- Missing-block recovery and corrupted-block detection.
- Parameter, configuration and source dependency validation.
- Concurrent process locking.
- Successful external SIGKILL recovery with zero QoI difference.

### Limitations

- Independent experimental validation remains a separate scientific task.
- Greenhouse UQ distributions are conditional scenarios.
- FP32 remains experimental for the refined greenhouse application.
- Physical power-loss recovery has not been tested.

DOI: https://doi.org/10.5281/zenodo.25791223


## v1.0.0-rc2 (2026-12-29)

- Successful clean-build regression testing.
- External SIGKILL checkpoint recovery test.
- Recovery of 100,000-sample calculation with zero reference error.

- BSD-3-Clause license and CITATION.cff metadata added after the initial tag.
- Installation, API, model development, verification, benchmark, checkpoint and reproducibility guides.
- No numerical changes in the documentation update.

## v1.0.0-rc1 (2026-12-29)

Initial tracked release candidate; includes development stages below. Historical stage names refer to scripts, not separate Git release tags.

- v0.1: scalar thermal RK4 CPU/GPU comparison.
- v0.2: two-device scalar workload with static weighted split.
- v0.3/v0.3.1: nine-state thermal chain, analytical verification and multi-GPU benchmark.
- v0.4: explicit FP32 kernels and accuracy comparison.
- v0.5: reusable block-based Monte Carlo execution and statistics.
- v0.6: SHA-256 checkpoint validation, atomic writes and simulated interruption tests.
- v0.7/v0.7.1: native CUDA executable and MATLAB comparison; child library isolation.
- v0.7.3: direct PTX benchmark with strict and FMA variants.
- v0.8: PTX and multi-PTX engine integration and recovery test.
- v0.9: pilot-based backend selection and nested-prefix convergence analysis.

Known limitations: synthetic model only; real application validation and actual abrupt process/power-loss recovery pending. No automated CI or generic native executable backend.
