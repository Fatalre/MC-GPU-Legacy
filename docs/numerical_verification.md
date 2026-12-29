# Numerical verification

The built-in benchmark is a synthetic nine-state linear thermal chain, not a greenhouse digital twin. Define u = T - Tenv, A with diagonal -2 and adjacent diagonals +1, and homogeneous shifted boundary states u_0 = u_10 = 0. Then du/dt = (G/C) A u, with u_j(0) = T0 + (j-5)*0.5 - Tenv for j=1..9. C is sampled uniformly in [20000,50000] J/K and G in [4,12] W/K; independent artificial draws.

A is real symmetric, so A = V D V^T and the reference is u(t) = V exp((G/C) D t) V^T u(0). The kernels apply classical explicit fourth-order Runge-Kutta, dt=60 s and 1440 steps (24 h). Absolute difference in temperature is expressed in K. Only terminal states are compared in existing tests; this can hide intermediate errors.

## Tests

Run from matlab/ after creating results/ and checkpoints/ and building the CUDA artifacts if needed:

| Script | Scope | Criteria in code |
|---|---|---|
| test_rk4nine_v03 | CPU and every detected GPU | analytical error < 1e-5 K; CPU/GPU difference < 1e-10 K |
| test_mc_run_v05 | CPU, GPU and dual GPU engine | compare to CPU reference |
| test_checkpoint_v06 | MATLAB GPU simulated interruption/resume | two recovered, three new blocks; reference < 1e-10 K; reject changed input |
| test_mc_run_v08 | PTX and dual PTX, both precisions | CPU FP64 difference < 1e-10 K for double, < 1e-3 K for single |
| test_checkpoint_ptx_v08 | strict PTX recovery | same recovery/reference and mismatch checks |
| benchmark_precision_v04 | FP32/FP64 analytical comparison | FP64 assertion < 1e-5 K; FP32 pass flag < 1e-3 K |
| benchmark_ptx_v073 | strict/FMA and three block sizes | relative to MATLAB same-precision result; pass flag < 1e-10 K (FP64) or < 1e-3 K (FP32) |

GPU loops in some historical tests can be skipped when zero GPUs are detected; confirm actual device outputs. A pass flag is not equivalent to a failing assertion; inspect the table and logs. Report results and environment rather than only the final banner.

Observed on the tested server: 10,000 sample CPU/GPUs maximum analytical difference about 1.30e-12 K, CPU/GPU difference zero in that run. At one million samples FP32 analytical error about 3.40e-5 K; maximum mean, standard deviation and tail-quantile differences vs FP64 approximately 6.67e-8, 1.10e-7 and 4.45e-6 K respectively.

## Release verification still required

- Corrupted block tests and controlled power-loss testing if feasible.
- Preserve raw verification outputs in a research archive.
- Actual physical application: independent reference, timestep refinement, trajectory/energy balances, comparison with observations and justified FP32/FP64 tolerances.
- Statistical adequacy for the quantities of interest: sample-size study, independent replications or suitable confidence calculations for mean, tails and exceedance probabilities.

Numerical agreement between implementations proves neither model validity nor physical prediction accuracy.

See [RC2 verification results](release_verification_rc2.md) for clean-build and external-process recovery results.
