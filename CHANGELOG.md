# Changelog

## v1.0.0-rc2 (2026-12-29)

- Successful clean-build regression testing.
- External SIGKILL checkpoint recovery test.
- Recovery of 100,000-sample calculation with zero reference error.

- BSD-3-Clause license and CITATION.cff metadata added after the initial tag.
- Installation, API, model development, verification, benchmark, checkpoint and reproducibility guides.
- No numerical changes in the documentation update.

## v1.0.0-rc1 (2026-12-29)

Initial tracked release candidate; includes development stages below. Historical stage names refer to scripts, not separate Git release tags.

- v0.1: scalar thermal RK4 CPU/GPU comparison.
- v0.2: two-device scalar workload with static weighted split.
- v0.3/v0.3.1: nine-state thermal chain, analytical verification and multi-GPU benchmark.
- v0.4: explicit FP32 kernels and accuracy comparison.
- v0.5: reusable block-based Monte Carlo execution and statistics.
- v0.6: SHA-256 checkpoint validation, atomic writes and simulated interruption tests.
- v0.7/v0.7.1: native CUDA executable and MATLAB comparison; child library isolation.
- v0.7.3: direct PTX benchmark with strict and FMA variants.
- v0.8: PTX and multi-PTX engine integration and recovery test.
- v0.9: pilot-based backend selection and nested-prefix convergence analysis.

Known limitations: synthetic model only; real application validation and actual abrupt process/power-loss recovery pending. No automated CI or generic native executable backend.
