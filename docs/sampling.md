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
