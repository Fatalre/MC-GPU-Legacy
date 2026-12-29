# Reproducibility and release checklist

For every study archive the exact Git commit/tag, source license and citation metadata, environment (MATLAB/toolboxes, OS/kernel, driver, CUDA compiler, host compiler, hardware/device order), random generator algorithm and seed, complete sample matrix P and its units/distributions/correlations, model inputs/arguments/forcing, solver step and duration, precision, backend, split and batch size, output definitions and acceptance tolerances. Keep generated results, calibration and convergence tables and raw benchmark/test logs in a separate research archive. Record uncertainty sources and physical validation data separately.

Use the same input realization order for precision and backend comparisons. For independent Monte Carlo draws, mean standard error is s/sqrt(N). Empirical 2.5%–97.5% output quantiles describe output variability, not confidence in estimated quantiles. Use appropriate uncertainty estimates for tails and correlations; do not apply the naive standard error to LHS or QMC without justification. No universal sample count or convergence rule is implemented.

Before publishing a version:
1. Verify a fresh clone, build and test on the documented hardware.
2. Verify citation metadata and the version in VERSION; record actual release date.
3. Confirm license rights and inspect tracked content for credentials, personal data, unreleased research and non-redistributable files.
4. Archive an immutable, tagged source snapshot; retain raw verification evidence and record its hash/DOI if separately deposited.
5. Publish a GitHub Release (after repository visibility and archive destination are approved), then archive via Zenodo or deposit a source archive manually. Do not invent a DOI; add a registered version DOI to citation metadata/README when appropriate without silently moving the source tag. Concept DOI can point to the software across versions.

The current tag v1.0.0-rc1 predates the license and citation commit. Do not repoint it: prepare a new tag with complete metadata and documentation. A release candidate may be archived if explicitly identified as such; do not claim final physical validation without evidence.
