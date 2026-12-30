# MC-GPU Legacy v1.0.0 — Release verification

Verification date: 2026-12-30.

## Tested environment

- Ubuntu 26.04.1 LTS
- AMD Ryzen 7 5700X
- 32 GB installed RAM
- NVIDIA Quadro M6000, 12 GB
- NVIDIA Quadro M4000, 8 GB
- NVIDIA driver 580.196.11
- Compute capability 5.2
- CUDA Toolkit 12.4.131
- GCC 13.4.0
- MATLAB R2025b
- Parallel Computing Toolbox
- System Identification Toolbox for historical identification workflows

## Clean build

All seven CUDA artifacts were generated from a clean
Git clone.

All 13 base-engine regression commands completed
successfully.

All 104 greenhouse QoI verification cases passed on both
Maxwell GPUs using FP64 strict and FMA PTX kernels.

## Numerical model

Nine-state grey-box greenhouse thermal model with
31 parameters and three historical forcing inputs.

The physically constrained model was numerically
verified over 26 deterministic parameter scenarios.

Selected RK4 timestep: 2.5 s.

FP64 FMA is the selected production precision.
FP64 strict remains the numerical reference.

FP32 is experimental for the refined greenhouse model
because the energy conservation acceptance criterion
was not satisfied throughout the tested parameter domain.

## Conditional Monte Carlo study

Three independent seed ensembles:

- 31001
- 31002
- 31003

Each ensemble contains 10,000 realizations.

All 30,000 realizations were recomputed from the clean
build. Input parameters, eight QoIs, energy closure,
finite-value diagnostics and statistical results matched
the original calculation exactly.

The earliest tested stable sample size was 5,000
realizations per seed under the stated convergence criteria.

The final pooled ensemble contains 30,000 realizations.

The uncertainty distributions describe conditional
engineering scenarios, not statistically calibrated
parameter probability distributions.

## Performance

All greenhouse benchmarks use FP64, identical input
realizations and the same RK4 timestep.

Median of three warmed-up measurements.

| N | Backend | Time (s) |
|---:|---|---:|
| 26 | CPU serial | 14.203388 |
| 26 | CPU parallel, 8 workers | 2.397070 |
| 26 | Quadro M6000 | 1.739929 |
| 26 | Quadro M4000 | 2.632836 |
| 520 | CPU parallel, 8 workers | 40.063698 |
| 520 | Quadro M6000 | 2.020441 |
| 520 | Quadro M4000 | 3.064328 |
| 520 | Dual GPU | 3.152536 |
| 5000 | Quadro M6000 | 3.283070 |
| 5000 | Quadro M4000 | 9.607175 |
| 5000 | Dual GPU | 3.400158 |
| 10000 | Quadro M6000 | 6.528820 |
| 10000 | Quadro M4000 | 16.921673 |
| 10000 | Dual GPU | 6.557601 |

At N=520, M6000 provided a measured workflow speedup
of 19.829 relative to eight CPU process workers.

The CPU implementation stores complete trajectories.
The specialized GPU kernel evaluates QoIs during
integration.

Therefore, the measured speedup describes the complete
numerical workflow, not hardware-only acceleration.

MATLAB startup, worker-pool startup, warm-up, checkpoint
I/O and report generation are excluded from kernel-workflow
benchmark timings. Worker-pool startup is recorded separately.

The M6000 was the fastest tested configuration for
all four tested workload sizes.

## Checkpoint reliability

See greenhouse_checkpoint_verification.md.

## Limitations

- Independent experimental validation is not established.
- Retrospective temporal holdout is not independent replication.
- Conditional UQ does not include complete measurement
  and forcing uncertainty.
- Physical power-loss recovery was not tested.
- FP32 is not accepted for production greenhouse UQ.
- Support for Maxwell is verified with CUDA 12.4 and
  MATLAB R2025b; future MATLAB releases may remove it.
- Existing checkpoint folders contain source dependencies
  tied to their original paths. Reproduce calculations in
  fresh checkpoint directories after relocation.

