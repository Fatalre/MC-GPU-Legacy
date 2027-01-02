# Performance benchmarks

Reported historical measurements from the project development server; raw logs and CSVs are not currently committed. These are observations, not hardware guarantees. Re-run from a clean clone before a public release. Tested MATLAB R2025b, CUDA 12.4, driver 580.196.11, Ryzen 7 5700X, Quadro M6000 and M4000.

## Nine-state RK4 (v0.3.1)

One million samples, 1440 integration steps. Warm-up followed by median of three measured calls; includes relevant transfers and gathering; pool creation and exact solution excluded.

| FP64 backend | Time (s) | Speedup vs CPU |
|---|---:|---:|
| Vectorized MATLAB CPU | 114.6425 | 1.00 |
| M6000 | 4.2955 | 26.69 |
| M4000 | 11.7293 | 9.77 |
| M6000/M4000, 72/28 | 3.4388 | 33.34 |

This is not a comparison against optimized multicore C++ or parfor. Static split is model- and hardware-specific.

## Precision comparison (v0.4, one million samples)

| GPU | FP64 (s) | FP32 (s) | FP64 / FP32 |
|---|---:|---:|---:|
| M6000 | 4.316955 | 0.163748 | 26.36 |
| M4000 | 11.731596 | 0.405565 | 28.93 |

Both used identical physical input draws with precision casts; FP32 is a change in arithmetic, not equal-precision acceleration. Maximum observed analytical FP32 error about 3.40e-5 K for this model.

## Direct PTX (v0.7.3, 100,000 samples, 128 threads)

| GPU | Precision | MATLAB s | FMA PTX s | Ratio | Max difference K |
|---|---|---:|---:|---:|---:|
| M6000 | FP64 | 0.462746 | 0.392888 | 1.178 | 7.11e-15 |
| M6000 | FP32 | 0.016896 | 0.014072 | 1.201 | 3.81e-6 |
| M4000 | FP64 | 1.190691 | 1.004246 | 1.186 | 7.11e-15 |
| M4000 | FP32 | 0.042245 | 0.035768 | 1.181 | 3.81e-6 |

Strict PTX produced zero difference in these comparisons. FMA changes rounding. Thread counts 64, 128 and 256 passed the historical pilot; 128 is a default, not a universal optimum.

## Native executable (v0.7.1)

At one million samples on M6000 FP32, MATLAB 0.163700 s, native kernel 0.139679 s, CUDA total 0.146438 s, full process 0.290941 s. Separate process and binary file exchange can eliminate kernel-only gains. Do not compare kernel events to full wall times without labelling the boundary.

## Reproduction

From matlab/ with output directories ready:
~~~matlab
benchmark_nine_v031([100000 1000000])
benchmark_precision_v04
benchmark_native_v071
benchmark_ptx_v073(100000)
~~~

Record hardware, clocks/load, numerical precision, sample size, step count, toolchain, warm-up, number of repetitions, timing scope and all failed configurations. Keep raw logs and CSVs outside the source tree or in a versioned research artifact.

## Final performance benchmark (v1.3.0)

FP64, one million realizations, 1,440 RK4 integration steps.

| Backend | Median time (s) |
|---|---:|
| CPU | 62.549 |
| M6000 PTX-FMA | 3.9975 |
| M6000/M4000 PTX-FMA, active pool | 3.2223 |
| Automatic backend, active pool | 3.2215 |

Maximum observed FP64 difference: 1.421085471520e-14 K.

See [v1.3.0 release verification](release_verification_v130.md)
for timing boundaries, verification results and limitations.
