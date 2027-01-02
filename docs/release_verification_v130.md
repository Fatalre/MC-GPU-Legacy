# MC-GPU Legacy v1.3.0 — Release verification

Verification date: 2027-01-02.

Release DOI: [10.5281/zenodo.25907421](https://doi.org/10.5281/zenodo.25907421).

## Scope

Performance optimization of the MATLAB Monte Carlo engine
using the synthetic nine-state RK4 thermal benchmark.

## Numerical verification

| Test | Result |
|---|---:|
| Frozen v1.2.0 baseline | 40/40 |
| Persistent pool smoke tests | 5/5 |
| Persistent pool benchmark | 24/24 |
| Batch and thread configurations | 30/30 |
| Backend crossover configurations | 62/62 |
| Automatic backend selections | 15/15 |
| Autonomous legacy regression commands | 18/18 |
| Boundary regression configurations | 100/100 |
| Final benchmark configurations | 20/20 |

## Numerical precision

- Final benchmark FP64 maximum difference:
  1.421085471520e-14 K.
- Boundary regression FP64 maximum difference:
  7.105427357601e-15 K.
- Boundary regression FP32 maximum difference:
  1.763020768308e-5 K.

The FP32 acceptance applies to the synthetic RK4Nine
benchmark, not the production greenhouse UQ model.

## Final benchmark

FP64, 1,000,000 realizations, 1,440 integration steps.
Median of three timed calls after warm-up.

| Backend | Wall time (s) | Speedup vs CPU |
|---|---:|---:|
| CPU | 62.549 | 1.00 |
| M6000 PTX-FMA | 3.9975 | 15.647 |
| Dual PTX-FMA | 3.2223 | 19.412 |
| Auto without pool | 4.0003 | 15.636 |
| Auto with active pool | 3.2215 | 19.416 |

Frozen v1.2.0 dual PTX-FMA baseline: 14.399 s.

Observed improvement of automatic execution with an
active pool relative to this baseline: 4.4696x.

Observed throughput: approximately 310,410 realizations/s.

## Initialization and timing boundaries

- Process pool startup: 7.911076 s.
- Cold dual-GPU call on 1,000 samples: 9.068319 s.
- Median automatic selection overhead on the one-million
  sample warm-pool case: 0.002315 s.

Warm multiple-GPU timings exclude one-time pool startup.
The baseline comparison includes the earlier pool lifecycle
costs and therefore represents an end-to-end workflow
improvement rather than a kernel-only acceleration.

## Limitations

- Calibration is hardware-, model-, and precision-specific.
- Automatic backend selection does not create a new pool.
- Explicit backends are required for checkpoint-enabled jobs.
- Checkpoints are not portable across engine source changes.
- Physical power-loss recovery was not tested.
- The full greenhouse scientific study was not repeated.
- Independent experimental greenhouse validation remains open.
- MATLAB may remove Maxwell support in a future release.
