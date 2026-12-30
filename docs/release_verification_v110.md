# MC-GPU Legacy v1.1.0 — Release verification

Verification date: 2026-12-30.

## Verified software revision

Commit: c52b14f3fa906354e7f50a56ccccd4c4ea58d524.

The numerical software was tested from a clean GitHub clone.

## Tested environment

- Ubuntu 26.04.1 LTS
- AMD Ryzen 7 5700X
- NVIDIA Quadro M6000, 12 GB
- NVIDIA Quadro M4000, 8 GB
- NVIDIA driver 580.196.11
- Compute capability 5.2
- CUDA Toolkit 12.4.131
- GCC 13.4.0
- MATLAB R2025b
- Parallel Computing Toolbox
- Statistics and Machine Learning Toolbox

## Backward compatibility

All existing numerical source files from v1.0.0
remained unchanged during development.

All seven CUDA artifacts were built successfully
for NVIDIA Maxwell SM 5.2.

All 13 base-engine regression commands passed,
including external process interruption and
checkpoint recovery testing.

## Sampling methods

- Ordinary Monte Carlo.
- Randomized Latin hypercube sampling.
- Scrambled Sobol quasi-Monte Carlo.

Supported marginal distributions include uniform,
normal, truncated normal, triangular, lognormal
and truncated lognormal.

Gaussian copula transformations support
positive-definite latent correlation matrices.

## Analytical verification

Five analytical test functions were evaluated at
four sample sizes using 32 independently seeded
replicates per method and sample size.

Sample sizes:

- 256
- 1024
- 4096
- 16384

All analytical acceptance tests passed.

Observed efficiency improvements are specific to
the chosen test functions and sampling designs,
and are not general performance guarantees.

## Statistical uncertainty

Mean, quantile and exceedance uncertainty
estimators passed analytical and regression tests.

Ordinary Monte Carlo uses independent-sample
statistical procedures.

Randomized LHS and Sobol designs use independent
replicates for uncertainty estimation.

Conservative replicate-based bounds are
distinguished from approximate intervals.

Coverage diagnostics were repeated successfully.

Approximate intervals do not guarantee nominal
coverage in arbitrary applications.

Conservative intervals may be wide or unbounded.
Unavailable intervals do not imply zero uncertainty.

All reported confidence levels are pointwise
unless explicitly stated otherwise.

## Scientific report export

Verified formats:

- CSV
- MAT
- PDF
- PNG at 300 DPI
- MATLAB FIG

All three sampling methods passed report
export tests and visual inspection.

## Final regression results

| Verification group | Passed | Total |
|---|---:|---:|
| Base-engine regression commands | 13 | 13 |
| New module tests | 6 | 6 |
| Analytical and coverage commands | 3 | 3 |
| Convergence visualization | 1 | 1 |
| Total regression commands | 23 | 23 |
| CUDA build artifacts | 7 | 7 |
| Reproduced statistical MAT fields | 46 | 46 |
| Identical statistical CSV reports | 9 | 9 |

All 46 compared statistical MAT fields matched
exactly using MATLAB isequaln.

Execution-time measurements were excluded
from exact reproducibility requirements.

All nine statistical CSV reports were
byte-for-byte identical.

## Scientific limitations

- Independent experimental validation of the
  greenhouse model remains a separate task.
- The greenhouse conditional UQ study does not
  represent a calibrated parameter probability model.
- New sampling methods were verified on analytical
  functions; no new greenhouse sampling comparison
  is claimed in this release.
- Approximate replicate confidence intervals do
  not provide universal coverage guarantees.
- Gaussian copula correlation is specified in
  latent Gaussian space, not necessarily as physical
  Pearson correlation between transformed marginals.
- Exact numerical reproducibility was verified in
  the specified software and hardware environment.
- Physical power-loss recovery remains untested.
- Future MATLAB releases may discontinue support
  for Maxwell GPUs.
