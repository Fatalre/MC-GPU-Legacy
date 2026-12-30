# Sensitivity analysis

Introduced in MC-GPU Legacy v1.2.0.

## Pearson correlation screening

API:

    [R,meta] = mc_sensitivity_pearson(P,Y);

Inputs:

- P: N-by-D matrix of sampled input parameters.
- Y: N-by-Q matrix of model outputs.
- Both matrices must contain finite real values.
- At least two paired observations are required.

Outputs:

- R: D-by-Q matrix of Pearson correlation coefficients.
- meta: diagnostic metadata and valid-pair indicators.

The implementation accepts single- and double-precision
inputs and performs statistical calculations in FP64.

Constant or numerically degenerate columns produce NaN
coefficients rather than artificial zero correlations.

Column scaling reduces overflow and underflow risks.

Pearson correlation measures linear association.
A zero coefficient does not establish independence.
It is not a causal or variance-based sensitivity index.

No p-values or confidence intervals are calculated
by this descriptive screening module.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

All nine test groups passed.

Maximum difference against MATLAB corrcoef:

    7.771561172376e-16

Extreme numerical scales, degenerate columns,
FP32 inputs and invalid-input rejection were verified.

Test command:

    test_mc_sensitivity_pearson_v120

## Spearman rank correlation screening

API:

    [R,meta] = mc_sensitivity_spearman(P,Y);

The input and output matrix conventions are identical
to those of the Pearson screening module.

Spearman correlation is calculated as the Pearson
correlation between ranked observations.

The mc_rank_columns helper assigns average ranks
to equal observations.

Diagnostic metadata includes the number of redundant
tied observations in each column, defined as the
sample count minus the number of unique values.

Spearman correlation detects monotonic association,
including nonlinear monotonic relationships.

It does not detect all forms of nonmonotonic
dependence and is not a variance-based sensitivity
index.

Constant columns produce NaN coefficients.

The core implementation does not require the
Statistics and Machine Learning Toolbox.
The verification script uses MATLAB corr and
tiedrank as independent references.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

- All 12 Spearman test groups passed.
- All nine Pearson regression tests passed.
- Average ranks matched MATLAB tiedrank exactly.
- Monotonic transformation invariance verified.

Maximum difference against MATLAB Spearman:

    8.881784197001e-16

Test command:

    test_mc_sensitivity_spearman_v120

## Partial rank correlation coefficient (PRCC)

API:

    [R,meta] = mc_sensitivity_prcc(P,Y);

PRCC estimates partial associations between ranked
input parameters and ranked model outputs while
controlling for the remaining nonconstant inputs.

The implementation uses:

- Average ranks for tied observations.
- QR-based orthogonal residual projections.
- SVD-based design-rank diagnostics.
- Condition number estimation.
- FP64 statistical computations.

Constant input columns are excluded from the
control space and receive undefined coefficients.

Rank-deficient active input designs are
conservatively rejected.

At least two residual dimensions are required.

The relative design-rank tolerance and normalized
residual-norm tolerance are both 1e-10.

These thresholds are implementation-specific
numerical safeguards, not universal criteria
for scientific applicability.

Undefined coefficients are represented by NaN.

Metadata reports design rank, singular values,
condition number, residual norms and valid pairs.

PRCC describes conditional statistical association.
It is not a causal or variance-based sensitivity
index and can be misleading for nonmonotonic
relationships.

No p-values or confidence intervals are calculated
by the screening module.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

- All 12 PRCC test groups passed.
- All 12 Spearman regression tests passed.
- All nine Pearson regression tests passed.
- Exact collinearity was correctly detected.
- Constant columns and undefined residuals were
  correctly handled.

Maximum difference against MATLAB partialcorr:

    1.665334536938e-15

Test design condition number:

    3.151553

Test command:

    test_mc_sensitivity_prcc_v120

## Morris elementary effects

API:

    [U,design] = mc_morris_design(D,R,levels,seed);

    [stats,EE,meta] = mc_morris_effects(U,Y,design);

The design generator creates randomized one-at-a-time
trajectories in the normalized unit cube.

Parameters:

- D: number of input parameters.
- R: number of independently randomized trajectories.
- levels: even grid level count, at least four.
- seed: random stream seed.

The classical Morris step is defined as:

    delta = levels / (2*(levels-1))

The evaluation budget is R*(D+1).

Each trajectory changes every parameter exactly once
using randomized directions and parameter order.

The generator preserves the global MATLAB random
stream and supports reproducible trajectory prefixes.

### Outputs

- mu: mean signed elementary effects.
- muStar: mean absolute elementary effects.
- sigma: sample standard deviation of effects.
- EE: R-by-D-by-Q elementary effect array.

Effects are calculated with respect to normalized
input coordinates.

A high standard deviation can indicate nonlinear
behavior or interactions. These contributions are
not separated by the Morris method.

The current implementation uses randomized
trajectories without trajectory optimization.

No confidence intervals are calculated at this stage.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

Four input parameters, 128 trajectories and six
grid levels were tested.

- All ten Morris verification groups passed.
- All 33 correlation regression tests passed.
- Analytical linear effects reproduced exactly
  within FP64 tolerance.
- Analytical interaction effects verified.
- Nonlinear behavior, nested trajectory prefixes
  and invalid trajectory rejection verified.

Maximum linear-model effect standard deviation:

    3.2911e-16

Test command:

    test_mc_morris_v120

## First-order Sobol sensitivity indices

API:

    [U,design] = mc_sobol_design(D,N,seed,method);

    [S,meta] = mc_sobol_first_order(U,Y,design);

The implementation uses the Jansen squared-difference
estimator for first-order variance-based sensitivity
indices.

Supported sampling methods:

- mc: ordinary Monte Carlo.
- sobol: randomized scrambled Sobol QMC.

The generator constructs a joint 2*D-dimensional
design and partitions it into matrices A and B.

The row layout is:

    A; B; AB_1; ...; AB_D

Each hybrid matrix AB_i is obtained by replacing
column i of A with column i of B.

The model evaluation budget is:

    N*(D+2)

Scrambled Sobol sampling requires a power-of-two N.

### Independent input assumption

Standard Sobol variance decomposition requires
independent random inputs.

Independent marginal transformations may be applied
to the normalized design before model evaluation.

Correlated Gaussian copula transformations must
not be used with this standard Sobol estimator.

Design validation checks dimensions and hybrid
matrix consistency. It cannot establish physical
or statistical independence of real model inputs.

### Numerical estimator

The first-order estimator is:

    S_i = 1 - mean((Y_B-Y_AB_i).^2)/(2*V)

V is the pooled population variance of outputs
evaluated at matrices A and B.

Statistical calculations use FP64.

Output scaling reduces numerical overflow and
underflow risks.

Constant reference outputs produce NaN indices.

Negative finite-sample estimates are retained.
No artificial clipping or normalization is applied.

Confidence intervals are not calculated at this stage.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

Test configuration:

- Three independent uniform input parameters.
- Base sample size N = 16384.
- Seed 52001.
- 81920 model evaluations per sampling method.
- Three analytical nonconstant output functions.
- One constant output for undefined-index testing.

Maximum absolute analytical errors:

| Sampling method | Maximum error | Acceptance tolerance |
|---|---:|---:|
| Ordinary Monte Carlo | 1.222038183263e-02 | 0.05 |
| Scrambled Sobol QMC | 1.125751466996e-05 | 0.025 |

For this test configuration, scrambled Sobol QMC
reduced the maximum analytical error by approximately
1086 times at the same model evaluation budget.

This observation is specific to the tested functions,
sample size and random seed. It is not a universal
efficiency guarantee.

All analytical, reproducibility, numerical scaling,
design validation and invalid-input tests passed.

All previous sensitivity and sampling regression
commands passed.

Test command:

    test_mc_sobol_first_order_v120

### Reference

Jansen, M.J.W. (1999).
Analysis of variance designs for model output.
Computer Physics Communications, 117, 35-43.

DOI: 10.1016/S0010-4655(98)00154-4

## Total-order Sobol sensitivity indices

API:

    [ST,meta] = mc_sobol_total_order(U,Y,design);

The total-order estimator uses the same pick-freeze
design and model outputs as the first-order estimator.

No additional model evaluations are required.

The Jansen total-order estimator is:

    ST_i = mean((Y_A-Y_AB_i).^2)/(2*V)

V is the pooled population variance of outputs
evaluated at matrices A and B.

The total-order index includes the individual
contribution of a parameter and all variance
contributions from interactions involving that
parameter.

For independent inputs, the population quantity

    ST_i - S_i

represents the combined interaction contribution
involving parameter i.

This difference does not identify individual
pairwise or higher-order interaction components.

### Numerical behavior

- FP64 statistical calculations.
- Output scaling for numerical robustness.
- Shared pick-freeze design validation.
- Undefined indices for constant reference outputs.
- Exact zero estimates for tested inactive parameters.
- No artificial clipping of finite-budget estimates.
- Explicit detection of estimates above one.

Finite-sample estimates may exceed one.

Differences between first-order and total-order
estimates can also be affected by sampling error.

Independent input parameters are required.

Confidence intervals are not calculated at this stage.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

Test configuration:

- Three independent uniform input parameters.
- Base sample size N = 16384.
- Seed 52001.
- 81920 model evaluations per sampling method.
- Three analytical nonconstant test functions.
- One constant-output test function.

Both first-order and total-order indices were
computed using identical model evaluations.

| Diagnostic | Ordinary MC | Scrambled Sobol QMC |
|---|---:|---:|
| Maximum analytical error | 4.520670698789e-03 | 1.110620147848e-05 |
| Maximum interaction error | 1.261215497635e-02 | 2.235817320889e-05 |
| Direct estimator difference | 1.443289932013e-15 | 3.996802888651e-15 |

For this test configuration, scrambled Sobol QMC
reduced the maximum total-order analytical error
by approximately 407 times at an identical
model evaluation budget.

This result is specific to the tested functions,
sample size and random seed.

A deterministic small-sample test verified that
a total-order estimate of 1.96 was retained
without clipping.

All numerical, analytical, reproducibility,
invalid-input and regression tests passed.

All nine Stage 6 regression commands completed
successfully.

Test command:

    test_mc_sobol_total_order_v120

Reference: Jansen (1999), DOI
10.1016/S0010-4655(98)00154-4.

## Replicate-based Sobol estimator uncertainty

API:

    report = mc_sobol_replicate_uncertainty( ...
        S,ST,seeds,alpha);

The input arrays S and ST have dimensions:

    D-by-Q-by-R

where D is the number of parameters, Q is the
number of model outputs, and R is the number
of independently randomized replicates.

Automated replicate study:

    [report,S,ST] = mc_sobol_replicates( ...
        modelFcn,D,N,seeds,method,alpha);

Supported methods are ordinary Monte Carlo
and randomized scrambled Sobol QMC.

Both first-order and total-order indices use
the same model evaluations within each replicate.

The total evaluation budget is:

    R*N*(D+2)

### Statistical method

The implementation calculates replicate means,
sample standard deviations, standard errors
and approximate pointwise Student-t confidence
intervals using R-1 degrees of freedom.

The default confidence level is 95 percent.

The independent randomized replicate is the
statistical analysis unit, not an individual
point of a QMC sequence.

Interaction contributions are calculated as
paired differences within each replicate:

    I_i = ST_i - S_i

The statistical analysis preserves the
dependence between the first-order and
total-order estimates within each replicate.

### Diagnostic safeguards

- Duplicate replicate seeds are rejected.
- At least two replicates are required.
- Undefined replicate estimates are not
  silently excluded.
- Degenerate replicate variance is flagged.
- Unavailable intervals are represented by NaN.
- Confidence intervals are not artificially clipped.
- Statistical calculations use FP64.

Unique seeds alone do not establish statistical
independence of externally supplied replicate data.

A zero observed replicate variance does not
establish zero estimator uncertainty.

### Verification

MATLAB R2025b verification completed on 2026-12-30.

The Student-t reference calculation matched
MATLAB exactly in the tested configuration.

Test configuration:

- Three independent uniform input parameters.
- Three nonconstant analytical output functions.
- One constant-output function.
- 16 independently seeded replicates.
- Base sample size N = 1024.
- Seeds 73101 through 73116.
- 81920 model evaluations per method.
- Identical evaluation budgets for MC and QMC.

Maximum absolute errors of replicate mean estimates:

| Quantity | Ordinary MC | Scrambled Sobol QMC |
|---|---:|---:|
| First-order | 1.238441854224e-02 | 2.070599316516e-04 |
| Total-order | 7.853836014784e-03 | 8.350143040070e-05 |

For the tested configuration, QMC reduced
these errors by approximately 59.8 and
94.1 times, respectively.

All statistical tables and replicate estimates
were reproduced exactly in repeated calculations.

Execution timing is excluded from exact
reproducibility comparisons.

All ten Stage 7 regression commands passed.

### Limitations

The confidence intervals are approximate,
pointwise, and based on replicate variability.

They are not simultaneous confidence regions
and do not correct finite-sample estimator bias.

Some ordinary MC confidence intervals did not
contain the analytical sensitivity index in
the Stage 7 test configuration.

In particular, an approximate interval for
the interaction contribution in an additive
model excluded the exact value of zero.

This outcome is retained as evidence of the
limitations of finite-budget inference.

Nominal coverage cannot be inferred from a
single collection of randomized replicates.

A broader empirical coverage study is required.

Test command:

    test_mc_sobol_uncertainty_v120

## Analytical sensitivity benchmarks

Stage 8 verifies the Sobol sensitivity estimators
using two nonlinear analytical benchmark functions.

### Benchmark functions

Ishigami:

- Three independent uniform input parameters.
- Input range: [-pi, pi].
- a = 7.
- b = 0.1.
- Nonmonotonic behavior and parameter interactions.

Sobol G-function:

- Six independent uniform input parameters.
- Input range: [0, 1].
- Coefficients: [0, 1, 4, 9, 19, 99].
- Strong and weak parameter contributions.

Analytical first-order, total-order and combined
interaction contributions are calculated directly
from known variance decomposition formulas.

### Convergence study

MATLAB R2025b verification completed on 2026-12-30.

Methods:

- Ordinary Monte Carlo.
- Randomized scrambled Sobol QMC.

Base sample sizes:

    256, 1024, 4096, 16384

Each configuration uses 32 seeded replicates.

The convergence study required 18104320
analytical model evaluations.

At N=16384, aggregate RMSE values were:

| Function | Index | MC | QMC |
|---|---|---:|---:|
| Ishigami | First-order | 0.008259204 | 0.000481484 |
| Ishigami | Total-order | 0.006736666 | 0.000245645 |
| Ishigami | Interaction | 0.011357123 | 0.000524688 |
| Sobol G | First-order | 0.007858477 | 0.000330533 |
| Sobol G | Total-order | 0.004039158 | 0.000262986 |
| Sobol G | Interaction | 0.008820060 | 0.000388318 |

The maximum absolute bias was 0.002109522,
below the prespecified tolerance of 0.025.

The maximum individual-index RMSE was
0.013314837, below the tolerance of 0.06.

All prespecified analytical accuracy criteria passed.

At the largest tested sample size, scrambled Sobol
QMC reduced aggregate RMSE by approximately
15.4 to 27.4 times at equal evaluation budgets.

QMC was not uniformly superior at every tested
sample size and for every estimator.

In particular, the maximum individual-index RMSE
for Sobol G at N=256 was higher for QMC than MC.

### Empirical confidence interval coverage

Coverage configurations:

- Base sample sizes 256 and 1024.
- 16 independently randomized replicates.
- 128 independent outer experiments per configuration.
- Nominal pointwise confidence level of 95 percent.

The coverage study required 68157440
analytical model evaluations.

All confidence intervals were available.

Aggregated empirical coverage ranges:

| Function | Method | Coverage range |
|---|---|---|
| Ishigami | MC | 94.01-96.35% |
| Ishigami | QMC | 95.05-96.88% |
| Sobol G | MC | 94.40-96.09% |
| Sobol G | QMC | 95.44-97.01% |

Across all 108 individual parameter-level
configurations, observed coverage ranged from
91.40625 to 99.21875 percent.

The total number of analytical model evaluations
in both Stage 8 studies was 86261760.

### Interpretation and limitations

These studies establish numerical verification
and empirical statistical performance for the
specified analytical functions and test settings.

They do not establish universal confidence
interval coverage or universal QMC superiority.

Coverage summaries aggregate potentially
dependent parameter-level outcomes and are
descriptive diagnostics, not independent
binomial samples.

The estimator confidence intervals remain
approximate and pointwise.

No estimator clipping, selective seed removal
or post hoc modification of acceptance
thresholds was performed.

### Reproduction

    verify_sobol_analytical_v120(outDir);

    verify_sobol_coverage_v120(outDir);

The resulting MAT files preserve raw estimates,
reference indices, seed information, confidence
limits and coverage diagnostics.

Execution timings are retained as metadata
and excluded from exact numerical comparisons.

## Greenhouse application

Global sensitivity analysis was applied to the
verified nine-state greenhouse thermal model
using 11 independent conditional input groups
and eight quantities of interest.

The study combines correlation screening,
Morris elementary effects, variance-based Sobol
indices and replicate-based statistical uncertainty.

All 264 final Sobol estimates satisfied the
prescribed absolute convergence criteria.

See [Greenhouse global sensitivity analysis](greenhouse_sensitivity_v120.md)
for configuration, results, verification and
scientific limitations.

## Scientific sensitivity visualization and report export

API:

    report = greenhouse_export_sensitivity_v120( ...
        stage8,stage9,outDir);

The exporter consumes previously verified analytical
and greenhouse sensitivity results without additional
model evaluations.

Supported figures:

- Pearson, Spearman and PRCC correlation heatmaps.
- First-order Sobol sensitivity heatmap.
- Total-order Sobol sensitivity heatmap.
- Combined interaction contribution heatmap.
- Morris and Sobol comparison for each of eight QoIs.
- Greenhouse sensitivity convergence diagnostics.
- Analytical Ishigami and Sobol G convergence.
- Empirical pointwise confidence interval coverage.

The exporter produces 17 scientific figures in
three formats:

- Vector PDF.
- PNG at 300 DPI.
- Editable MATLAB FIG.

Seven original CSV tables are copied without
numerical transformations or rounding.

A structured MATLAB report preserves sensitivity
estimates, confidence intervals, convergence
diagnostics and scientific scope metadata.

### Interpretation

Morris effects describe changes in normalized
input coordinates.

Standard Sobol indices require independent inputs.

Combined interaction contributions are calculated
as paired total-order minus first-order estimates.

Approximate 95 percent confidence intervals are
pointwise, not simultaneous confidence regions.

Finite-sample estimates and confidence limits are
not artificially clipped to the unit interval.

The PCM temperature-range duration is explicitly
identified as a phase-transition proxy.

Empirical coverage figures display parameter-level
means and ranges, not additional confidence intervals.

A resolved sensitivity index satisfies the specified
numerical precision and convergence criteria.
This does not imply statistical significance.

### Verification

MATLAB R2025b verification and visual inspection
completed on 2026-12-30.

- All 17 scientific figures verified.
- All 51 PDF, PNG and FIG files generated.
- All editable FIG files successfully opened.
- All seven copied statistical CSV tables identical.
- Structured MAT report verified.
- Original numerical sensitivity tables unchanged.
- Common analytical legends visually verified.
- Logarithmic convergence axes verified.
- Scientific limitations preserved.

Independent experimental validation is not established.

Test command:

    test_greenhouse_export_sensitivity_v120( ...
        stage8,stage9,outDir);
