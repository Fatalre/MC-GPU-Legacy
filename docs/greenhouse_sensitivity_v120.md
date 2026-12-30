# Greenhouse global sensitivity analysis

MC-GPU Legacy v1.2.0

## Scientific scope

Sensitivity analysis of the physically constrained
nine-state greenhouse thermal model verified in
MC-GPU Legacy v1.0.0.

The study preserves the original 31 physical
parameters, historical forcing histories, initial
conditions and conditional uncertainty specification.

Eleven independent random parameter groups are
considered. Physical parameters belonging to
the same group share a common multiplier.

The study does not establish independent
experimental validation of the greenhouse.

## Numerical configuration

- MATLAB R2025b.
- NVIDIA Quadro M6000.
- Compute capability 5.2.
- CUDA PTX FP64 FMA solver.
- Historical sampling interval: 10 s.
- RK4 integration timestep: 2.5 s.
- 17280 historical observations.
- Eight Day 2 quantities of interest.
- Checkpoint batch size: 2000.

## Correlation screening

The original three ordinary Monte Carlo ensembles
from v1.0.0 were reused:

- Seed 31001.
- Seed 31002.
- Seed 31003.

Each ensemble contains 10000 realizations.

Pearson, Spearman and partial rank correlation
coefficients were calculated for individual
ensembles and the pooled 30000-realization ensemble.

The maximum observed across-seed coefficient
range was 0.04440328383992.

Correlation coefficients describe statistical
association and are not variance contributions
or causal effects.

## Morris elementary effects

Configuration:

- 11 input groups.
- 128 trajectories.
- Six grid levels.
- Seed 91001.
- 1536 model evaluations.

Mean signed effects, mean absolute effects and
standard deviations were calculated for all
eight quantities of interest.

Elementary effects refer to normalized
input coordinates.

Morris results were reproduced exactly during
the final numerical audit.

## Sobol global sensitivity analysis

Configuration:

- Randomized scrambled Sobol QMC.
- 16 independently seeded replicates.
- Seeds 92001 through 92016.
- Joint design dimension: 22.
- Base sample sizes: 256, 512, 1024 and 2048.
- Final base sample size: 2048.
- Jansen first-order and total-order estimators.

The final Sobol study required 425984
model evaluations.

Nested block prefixes were reused to evaluate
convergence without additional model evaluations.

Approximate pointwise 95 percent confidence
intervals were calculated from independent
randomized replicates.

Paired total-order minus first-order differences
describe the combined interactions involving
each parameter group.

### Convergence criteria

The following absolute criteria were used:

- Confidence interval half-width <= 0.03.
- Change of mean estimate from previous
  tested sample size <= 0.03.

All 264 sensitivity estimates satisfied both
criteria at base sample sizes 512, 1024
and 2048.

The final results retain the largest tested
base sample size of 2048.

### Main total-order sensitivity results

| Quantity of interest | Dominant input group | ST |
|---|---|---:|
| Minimum air temperature | UA_AirFactor | 0.77979 |
| Maximum air temperature | UA_AirFactor | 0.49898 |
| Air temperature amplitude | UA_WaterGravelFactor | 0.56985 |
| Maximum PCM temperature | UA_PCMSoilFactor | 0.65866 |
| Maximum PCM net heat | PCM_LatentHeat | 0.89600 |
| Maximum gravel energy increase | UA_WaterGravelFactor | 0.61788 |
| Final gravel energy change | UA_WaterGravelFactor | 0.92712 |
| Phase-temperature-range duration | PCM_PhaseTemperature | 0.56949 |

## Phase-temperature sensitivity

Temperature of phase transition was the dominant
input group for the duration of PCM temperature
within the fixed 35-40 degC observation range.

| Index | Estimate | CI95 lower | CI95 upper |
|---|---:|---:|---:|
| First-order | 0.56561 | 0.56473 | 0.56648 |
| Total-order | 0.56949 | 0.56857 | 0.57041 |
| Combined interaction | 0.0038855 | 0.0026576 | 0.0051134 |

The individual effect dominates the estimated
variance contribution of this input group.

The parameter was not among the three leading
groups in the correlation screening results.

This illustrates the usefulness of variance-based
sensitivity analysis in addition to correlation
screening.

The result is consistent with a potentially
nonmonotonic input-output relationship, but
the relationship shape requires separate analysis.

The temperature-range duration is a phase proxy.
It is not a direct measurement of phase fraction
or complete phase-transition duration.

## Numerical performance and reproducibility

The Sobol study completed all 425984 evaluations.

The sum of recorded GPU block computation times
was approximately 460.703 s.

The sum of checkpoint-run wall times was
approximately 471.092 s.

These times do not include the entire analysis
and reporting workflow.

Maximum relative numerical energy closure:

    1.590939277386e-11

Final audit:

- All 16 randomized designs regenerated exactly.
- All transformed parameter matrices matched.
- All nested first-order and total-order estimates
  reproduced exactly from preserved model outputs.
- All four statistical tables reproduced exactly.
- All 264 final sensitivity estimates satisfied
  the prescribed convergence criteria.
- One complete Sobol replicate containing 26624
  evaluations was recovered from 14 checkpoint
  blocks without new computation.
- Recovered model output and diagnostic arrays
  matched the saved data exactly.
- Morris numerical results reproduced exactly.

The checkpoint comparison is a recovery workflow
measurement, not a hardware acceleration benchmark.

## Limitations

- Independent experimental validation is not
  established.
- Distributions are conditional engineering
  scenarios, not calibrated parameter probabilities.
- Input independence is an assumption between
  the 11 random input groups.
- Correlation within each grouped multiplier is
  retained.
- Measurement and forcing uncertainties are
  not propagated.
- Total-order indices include interaction
  contributions and need not sum to one.
- Confidence intervals are approximate, pointwise,
  and describe replicate-based numerical
  estimation uncertainty.
- Finite-budget estimator bias is not corrected.
- Absolute convergence criteria do not establish
  equal relative accuracy for very small indices.
- Numerical energy closure does not establish
  independent physical model validity.
- Research inputs and raw evidence require their
  own publication and access permissions.

## Reproduction

    test_greenhouse_sensitivity_v120(refRoot,outDir);

    greenhouse_screening_v120(refRoot,outDir);

    greenhouse_morris_v120(refRoot,outDir);

    greenhouse_sobol_study_v120(refRoot,outDir);

    verify_greenhouse_sensitivity_v120(refRoot,outDir);

The greenhouse application requires the frozen
v1.0.0 research evidence package.

Use fresh checkpoint directories when relocating
the study.
