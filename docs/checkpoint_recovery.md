# Checkpoint and recovery

Use a unique, persistent absolute directory with only ASCII letters, digits, underscores, dots, slashes and hyphens in its canonical path. Python 3, a JVM and a local Linux filesystem supporting file locks, atomic same-directory rename and fsync are required. Do not assume equivalent durability on network filesystems.

~~~matlab
rng(42,'twister');
P = [20000+30000*rand(10000,1),4+8*rand(10000,1)];
model = model_rk4nine('strict');
opts = struct('backend','gpu','precision','double','batchSize',2048);
opts.checkpointDir = fullfile(pwd,'job_test');
[Y,stats,info] = mc_run(model,P,opts);
~~~

Persist P, model configuration and opts independently before launching long jobs. On restart use the identical effective input matrix, source files, model args, backend, precision, batch size, GPU indices and split. For PTX, keep the PTX file path/content and thread count unchanged. Changing hashed files (including mc_run or mc_checkpoint) invalidates old job compatibility. Set stopAfterBlocks=Inf for normal runs.

The manifest records the effective *cast* input hash, size and class, selected kernel source hash, engine/helper hashes, arguments, output count, backend settings and explicitly listed source dependencies. PTX adds the descriptor and artifact automatically. Each block validates its index range, job hash, output shape, expected class, finite values and result SHA-256. Changes lost by input casting are not distinguished. Random generator state, MATLAB/driver versions and arbitrary transitive dependencies are not automatically captured.

A Java OS lock prevents competing jobs using the same directory. A temporary v7.3 MAT file is written, fsynced via Python, atomically renamed, then the directory is fsynced. Interrupted temporary files may remain. Do not edit manifest or blocks; corrupt checkpoints fail validation rather than silently recomputing. Preserve the failed job for diagnosis, and use a new directory for a fresh run.

Only finished blocks are stored, not intermediate RK4 time steps. A half-computed block is recomputed. The engine still allocates full input and output arrays and reloads all valid blocks during resume.

Historical tests simulate interruption after two of five blocks (N=10000, batch=2048), resume in the same MATLAB process, recover two blocks and calculate three; changed input is rejected and the reference agrees to the defined tolerance. This is not evidence of recovery through actual power loss or a killed process. Perform separate process tests before claiming that capability.

## External process recovery

RC2 additionally passed an external SIGKILL test with 100,000 samples. Two completed blocks were recovered in a new MATLAB process and 47 blocks were computed. Maximum CPU-reference difference was 0 K. Physical power-loss testing remains pending.

## v1.3.0 persistent pool compatibility

Explicit multi-GPU backends support optional pool reuse.
The backend='auto' mode rejects checkpoint-enabled jobs
to prevent unintended changes in the effective backend
after a process restart.

The calibrated split='auto' mode resolves the effective
numeric split before checkpoint validation.
