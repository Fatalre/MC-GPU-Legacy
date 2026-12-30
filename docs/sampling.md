# Sampling and uncertainty analysis

## Ordinary Monte Carlo

MATLAB API:

    [P,meta,U] = mc_sample(spec,N,seed,R);

Arguments:

- spec: distribution specification structure array.
- N: number of realizations.
- seed: integer random seed.
- R: optional latent Gaussian correlation matrix.
- P: generated N-by-D parameter matrix.
- meta: sampling metadata.
- U: independent base uniform samples.

## Supported distributions

| Distribution | Parameters | Bounds |
|---|---|---|
| uniform | [] | Finite lower and upper bounds |
| normal | [mean standard_deviation] | Finite or infinite |
| lognormal | [log_mean log_standard_deviation] | Nonnegative lower bound |
| triangular | mode | Finite lower and upper bounds |

Each specification contains:

- name
- distribution
- lower
- upper
- parameters

Finite bounds on normal and lognormal distributions
define truncated distributions.

The inverse distribution transformation is used instead
of clipping generated physical parameters.

## Correlations

Dependencies are introduced through a Gaussian copula.

The input correlation matrix must be symmetric,
positive definite and have a unit diagonal.

The matrix represents latent Gaussian correlations.
For non-Gaussian marginals, physical Pearson correlations
are not generally equal to latent correlations.

## Reproducibility

The sampler uses a dedicated MT19937 random stream.

Global MATLAB RNG state is preserved.

The independent base uniform samples have a stable prefix
when increasing the number of realizations with the same seed.

The historical sampling sequences used in v1.0.0
remain unchanged.

## Verification

test_mc_sample_v110 verifies:

- Fixed-seed reproducibility
- Global RNG isolation
- Nested sample prefixes
- Parameter bounds
- Agreement with analytical marginal means
- Gaussian correlation
- Invalid correlation rejection

No GPU or Statistics and Machine Learning Toolbox
is required for ordinary Monte Carlo sampling.

## Latin hypercube sampling

MATLAB API:

    [P,meta,U] = mc_sample_lhs(spec,N,seed,R);

Randomized independent permutations and within-stratum
uniform samples provide one observation per probability
stratum in every independent base dimension.

The implementation uses a dedicated MT19937 stream
and preserves the global MATLAB RNG state.

All previously supported marginal distributions
and Gaussian copula correlations are available.

Exact marginal stratification is guaranteed in the
independent base uniform design, but generally not
after the Gaussian copula transformation.

Increasing N generates a new Latin hypercube design.
Nested sample prefixes are not guaranteed.

Statistical estimation errors must be assessed using
independently randomized replicate designs rather
than naive iid standard errors.

Verification: test_mc_sample_lhs_v110.

## Randomized Sobol QMC

MATLAB API:

    [P,meta,U] = mc_sample_sobol(spec,N,seed,R);

Requires Statistics and Machine Learning Toolbox.

The implementation uses MATLAB sobolset with
MatousekAffineOwen randomization.

Sample sizes must be powers of two, with N >= 2.

Skip and leap are set to zero.

The global MATLAB RNG state is restored after
generation, including exceptional execution paths.

Identical seeds and dimensions reproduce the same
randomized base uniform design in MATLAB R2025b.

Nested base sample prefixes are supported.

Multiple independently randomized designs are
required for statistical estimation uncertainty.

The Gaussian copula transformation can alter
the original marginal stratification properties.

Verification: test_mc_sample_sobol_v110.

## Analytical sampling verification

The analytical benchmark compares ordinary Monte Carlo,
randomized LHS and scrambled Sobol QMC at equal sample sizes.

Sample sizes: 256, 1024, 4096 and 16384.

Each method and sample size uses 32 seeded replicates.

Five analytical functions cover additive behavior,
parameter interactions, nonlinear behavior,
discontinuous thresholds and correlated normal inputs.

All analytical acceptance tests passed on MATLAB R2025b.

At N=16384, the empirical MC-to-Sobol RMSE ratios were
1569.2 for the interaction function,
4330.9 for the exponential function,
9.10 for the discontinuous function and
70.20 for the correlated-normal function.

The additive Sobol result reached floating-point
precision and is not used as a general efficiency claim.

These results describe the tested analytical functions.
They are not hardware speedups or guarantees for
arbitrary physical models.

Verification: benchmark_sampling_analytic_v110.

## Mean estimation uncertainty

MATLAB API:

    S = mc_mean_uncertainty(values,'iid',0.05);
    S = mc_mean_uncertainty(values,'replicates',0.05);

The iid mode requires independent model outputs.

The replicates mode requires independent estimates
from randomized equal-budget sampling designs.

For LHS and randomized Sobol, standard errors are
computed across independent replicate estimates,
not across dependent observations within a design.

Student-t confidence intervals are approximate.
Zero observed replicate variance is explicitly flagged.

Coverage verification used 128 independent
experiments, 16 replicates and 256 samples per
replicate, giving 4096 model evaluations per
experiment.

Observed nominal 95% interval coverage:

| Method | Interaction | Exponential |
|---|---:|---:|
| MC | 96.875% | 95.3125% |
| LHS | 96.09375% | 96.875% |
| Sobol | 93.75% | 94.53125% |

No degenerate intervals were observed.

Coverage results are specific to the tested functions
and do not guarantee nominal coverage in general.

Verification:

- test_mc_mean_uncertainty_v110
- benchmark_sampling_coverage_v110

## Quantile and exceedance uncertainty

MATLAB API:

    S = mc_tail_uncertainty(Y,p,thresholds,'iid',0.05);

    S = mc_tail_uncertainty(Y,p,thresholds,'replicates',0.05);

The iid mode accepts an N-by-D matrix of independent
model outputs.

The replicates mode accepts an N-by-D-by-R array
of equal-budget independently randomized designs.

One exceedance threshold is required per output.

### Ordinary Monte Carlo

Quantile confidence intervals use binomial
order statistics.

Exceedance probabilities use Clopper-Pearson
binomial confidence intervals.

### LHS and randomized Sobol

Point quantile estimates use midpoint-interpolated
quantiles within independently randomized replicates.

Primary conservative confidence bounds use
Hoeffding concentration across independent designs
and empirical CDF inversion for quantiles.

The conservative bounds assume unbiased replicate
CDF estimates and independent randomized designs.

Conservative bounds may be wide or unbounded,
especially for extreme quantiles and limited
numbers of replicates.

Approximate Student-t replicate intervals are
reported separately and may not achieve nominal
coverage for arbitrary output distributions.

Zero replicate variance disables approximate
interval reporting, but conservative bounds remain
available.

Zero observed exceedances do not establish zero risk.

### Verification

Initial inverse-empirical-CDF replicate quantiles
exhibited systematic median bias and zero observed
coverage for stratified uniform medians.

Midpoint interpolation substantially reduced
this bias.

At N=1024 and 16 replicates, approximate uniform
median interval coverage improved from 0% to
96.875% for both LHS and Sobol.

Conservative intervals covered all tested quantities
in the revised analytical coverage study.

This does not imply that the intervals are narrow
or that approximate intervals have universal coverage.

For precise rare-event inference, consider independent
ordinary Monte Carlo or additional randomized designs.

Verification:

- test_mc_tail_uncertainty_v110
- benchmark_tail_coverage_v110

## Scientific visualization and report export

The mc_export_uncertainty function provides unified
report generation for ordinary Monte Carlo, Latin
hypercube and randomized Sobol sampling.

Supported outputs:

- Mean uncertainty tables in CSV.
- Quantile uncertainty tables in CSV.
- Exceedance probability tables in CSV.
- Structured MATLAB MAT reports.
- Empirical cumulative distribution functions.
- Quantile confidence interval visualization.
- Exceedance probability visualization.
- Vector PDF figures.
- PNG figures exported at 300 DPI.
- Editable MATLAB FIG files.

The figures distinguish primary and approximate
confidence intervals and display the requested
pointwise confidence level.

Unbounded or unavailable quantile intervals are
explicitly identified. Their omission from a plot
does not imply zero uncertainty.

An unavailable approximate interval is not
interpreted as zero probability or zero variance
of the underlying model output.

For precise numerical confidence limits, use the
exported CSV tables rather than visual estimates
from figures.

The plot_sampling_verification_v110 function
provides equal-budget analytical convergence
comparisons for MC, LHS and scrambled Sobol sampling.

All three report export configurations passed
automated tests and visual inspection in MATLAB R2025b.

