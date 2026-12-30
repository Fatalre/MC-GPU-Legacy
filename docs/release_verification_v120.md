# MC-GPU Legacy v1.2.0 — Release verification

Verification date: 2026-12-30.

## Tested numerical revision

Git commit: 835569c.

All numerical verification was performed using a clean
Git clone.

## Tested environment

- Ubuntu 26.04.1 LTS
- AMD Ryzen 7 5700X
- NVIDIA Quadro M6000
- NVIDIA Quadro M4000
- Compute capability 5.2
- NVIDIA driver 580.196.11
- CUDA Toolkit 12.4.131
- GCC 13.4.0
- MATLAB R2025b
- Parallel Computing Toolbox
- Statistics and Machine Learning Toolbox

## Clean build and regression

All seven CUDA artifacts were rebuilt successfully.

Regression verification included:

- 13 base-engine regression commands.
- 10 v1.1.0 regression commands.
- 7 v1.2.0 sensitivity module regression commands.
- 2 analytical sensitivity benchmark commands.

All 32 commands completed successfully.

The previously released numerical source files
remain unchanged.

## Statistical reproducibility

Five statistical MAT result files were compared.

All 65 selected top-level fields matched exactly:

- 46 fields from v1.1.0 statistical studies.
- 19 fields from v1.2.0 analytical sensitivity studies.

All 13 statistical CSV files matched byte for byte.

Execution timing was excluded from numerical
reproducibility comparisons.

## Analytical sensitivity verification

The analytical verification includes Ishigami and
Sobol G benchmark functions.

First-order and total-order Sobol indices,
interaction contributions, convergence and empirical
confidence interval coverage were investigated.

The repeated analytical sensitivity studies required
86,261,760 model evaluations.

Observed accuracy and empirical coverage are specific
to the tested configurations and sampling budgets.

## Greenhouse global sensitivity analysis

The greenhouse application uses the frozen physically
constrained thermal model and conditional uncertainty
scenario introduced in previous releases.

Configuration:

- Nine thermal states.
- 31 model parameters.
- 11 independent uncertain parameter groups.
- Eight quantities of interest.
- 17,280 historical forcing observations.
- Historical sampling interval: 10 s.
- Fixed RK4 integration step: 2.5 s.
- FP64 FMA CUDA PTX production backend.

The greenhouse application includes Pearson,
Spearman, PRCC, Morris and Sobol sensitivity methods.

### Fresh numerical reproduction

| Quantity | Result |
|---|---:|
| Morris evaluations | 1536 |
| Sobol evaluations | 425984 |
| Total fresh evaluations | 427520 |
| Newly calculated checkpoint blocks | 225 |
| Recovered blocks during fresh calculation | 0 |
| Compared MAT files | 19 |
| Compared numerical fields | 185 |
| Maximum QoI difference | 0 |
| Maximum energy diagnostic difference | 0 |
| Maximum relative energy closure | 1.590939277386e-11 |

All compared numerical fields matched exactly.

Execution-specific metadata and timings were excluded.

Five greenhouse statistical CSV files matched
byte for byte.

### Sobol convergence

Sixteen independently randomized scrambled Sobol
replicates were evaluated.

Seeds: 92001 through 92016.

Nested base sample sizes:

- 256
- 512
- 1024
- 2048

The final analysis contains 264 first-order,
total-order and interaction estimates.

All 264 estimates met the predefined numerical
resolution criteria at the final tested sample size.

Resolution does not establish statistical
significance or simultaneous confidence coverage.

### Checkpoint verification

A separate complete checkpoint recovery test
successfully recovered all 14 blocks of the selected
Sobol replicate without new model evaluations.

Morris numerical reproduction also passed.

## Scientific report export

The scientific report contains 17 figures.

Each figure was exported in:

- Vector PDF.
- PNG at 300 DPI.
- Editable MATLAB FIG.

All 51 figure files passed automated export checks.

Seven numerical report CSV files matched byte for byte.

The complete structured MATLAB sensitivity report
matched exactly.

Figure files are not required to be byte-identical
because rendering metadata can differ.

## Reproducibility tools

Portable comparison functions:

    verify_statistical_reproducibility_v120( ...
        oldResults,stage8,newResults)

    verify_greenhouse_reproducibility_v120( ...
        originalStage9,repeatedStage9)

These functions compare existing numerical evidence
packages rather than rerunning model evaluations.

## Scientific limitations

- Independent experimental greenhouse validation
  is not established.
- The greenhouse UQ and sensitivity results are
  conditional on the selected parameter distributions.
- Standard Sobol decomposition assumes independent
  uncertain inputs.
- Approximate pointwise confidence intervals do not
  guarantee simultaneous coverage.
- Empirical coverage and QMC efficiency results are
  specific to the evaluated benchmark configurations.
- Measurement, forcing and model-form uncertainties
  are not fully propagated.
- The PCM phase-temperature duration is a proxy,
  not a directly measured phase fraction.
- FP32 is not accepted for production greenhouse UQ.
- Physical power-loss checkpoint recovery remains
  untested.
- Future MATLAB releases may remove Maxwell support.
