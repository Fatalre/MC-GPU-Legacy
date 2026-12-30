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
