# MATLAB API reference

The current API executes a user-supplied deterministic kernel for a fixed sample matrix. Sampling is external: no automatic distribution fitting, sensitivity analysis or model validation is implemented.

## [Y,stats,info] = mc_run(model,P,opts)

P: finite, nonempty, real numeric N-by-k matrix. Rows are realizations; columns are model parameters. Use a dense CPU matrix. The engine casts the entire input to the requested precision. opts is optional; unspecified fields use these defaults.

| Option | Default | Meaning |
|---|---|---|
| backend | 'gpu' | cpu, gpu, multigpu, ptx, multiptx |
| precision | 'double' | double (FP64) or single (FP32) |
| gpuIndex | 1 | One-based MATLAB index for single GPU |
| gpuIndices | [1 2] | Two unique MATLAB indices for dual GPU |
| split | 0.72 | Fraction of each block assigned to first device; strictly between 0 and 1 |
| batchSize | 100000 | Positive integer; maximum realizations per block |
| checkpointDir | '' | Empty disables persistent checkpoints; otherwise use a dedicated directory |
| stopAfterBlocks | Inf | Test hook: throw MCGPU:TestInterrupt after this many newly completed blocks |
| ptxThreads | 128 | Positive integer up to 1024, also subject to device/kernel limits |
| checkpointSources | not set | Optional cell array of additional source file paths to hash |

The model struct requires nout (positive output count) and kernel64/args64 for double or kernel32/args32 for single. The selected kernel must be a named file when checkpointing. PTX also requires the corresponding ptx64/ptx32 descriptor (file, entry, prototype, args). See [model development](model_development.md).

| Backend | Execution |
|---|---|
| cpu | Direct vectorized MATLAB kernel |
| gpu | MATLAB gpuArray + arrayfun |
| multigpu | Two process workers, one GPU each, static split |
| ptx | MATLAB parallel.gpu.CUDAKernel |
| multiptx | Two process workers, one CUDAKernel per GPU |

Dual-GPU modes require two available GPUs and no pre-existing pool; the engine creates and closes its own Processes pool. The separate native CUDA executable is used by benchmark_native_v071, not an mc_run backend.

Y is an N-by-nout CPU matrix of the selected precision in original input order. All results must be finite. The full input and output are retained in host RAM; batching limits per-block device allocation but is not out-of-core processing.

stats contains double row vectors: mean, std (sample normalization), min, max, p025, median, p975. The last three use sorted values at ranks max(1,ceil(p*N)), including the field called median (not the midpoint median for even N).

info fields: N, backend, precision, batchSize, resumedBlocks, newBlocks, computeSeconds, wallSeconds, samplesPerSecond. computeSeconds covers the block loop including transfers, checkpoint reads/writes, progress output and recovery; wallSeconds also covers backend setup and final statistics but excludes earlier input casting/output allocation and later teardown. samplesPerSecond counts all N rows including restored rows; not a pure kernel throughput metric.

## [plan,results] = mc_autoplan(model,P,opts,tolerance)

opts is required. Requested precision defaults to double and batchSize to 100000. A CPU double reference is mandatory even when requesting single. tolerance is a positive scalar or vector of length nout, in the units of each output.

The pilot consists of min(N,2*batchSize) approximately equally spaced input rows. It tests CPU, available single GPU modes, PTX if a corresponding model field exists, and dual GPU modes when N >= 2*batchSize and two GPUs are detected. It disables checkpoints and simulated interruptions during calibration. Failed candidates are marked invalid. Acceptance is a maximum absolute error test per output against the CPU FP64 pilot; this is not a bound over untested rows.

Predicted total = measured pilot elapsed + (N-pilotN)/pilotN * pilot computeSeconds. The valid minimum is selected; calibration overhead and repeated pilot evaluation are not included in the prediction. No warm-up repetitions, automatic precision search or automatic split optimization are implemented.

plan fields: options (original options with selected backend), backend, precision, totalSamples, pilotSamples, tolerance, calibration. results columns: Backend, Pilot_Total_s, Pilot_Compute_s, Estimated_Total_s, Maximum_Error, Passed. Execute mc_run(model,P,plan.options) separately.

## results = mc_convergence(Y,sizes)

Requires finite real numeric Y with at least two rows. sizes is optional; unique integer prefix lengths in [2,N] are used, with invalid sizes removed. The default includes N and standard sample counts from 200 to 1000000, filtered to bounds.

Returns one row per sample size and output. Columns: N, Output (one-based), Mean, STD, SEM, P025, P975, Mean_CI95_Low, Mean_CI95_High, Delta_Mean, Delta_STD, Delta_P025, Delta_P975. Quantiles use nearest ranks (ceil). SEM = sample STD / sqrt(N). Mean CI uses mean +/- 1.96*SEM, an approximate normal interval for independent draws; it is not an output prediction interval or quantile uncertainty interval. Deltas are absolute differences against the preceding prefix; first deltas are NaN. Convergence need not be monotonic.

## model = model_rk4nine(variant)

Returns the built-in nine-state thermal benchmark descriptor. Optional variant 'strict' (default) or 'fma' chooses the PTX artifact only; MATLAB kernels remain unchanged. Default arguments: T0=20 deg C, Tenv=45 deg C, dt=60 s, steps=1440. Outputs are final temperatures, not trajectories.

## mc_checkpoint(action,...)

Internal helper; users configure mc_run instead. Actions are open, read, write. Open returns state and onCleanup guard for a Java file lock; read returns found and result; write persists a new verified block. See [checkpoint recovery](checkpoint_recovery.md).
