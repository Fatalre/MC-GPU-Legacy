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
