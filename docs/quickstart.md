# Quick start

From the repository root run MATLAB with the matlab directory on its path. For script-based tests change working directory to matlab/. Create results/ and checkpoints/ first (see [installation](installation.md)).

~~~matlab
rng(42,'twister');
N = 15000;
P = [20000+30000*rand(N,1), 4+8*rand(N,1)];
model = model_rk4nine('strict');
opts = struct('backend','cpu','precision','double','batchSize',4096);
[Yref,statsRef,infoRef] = mc_run(model,P,opts);

opts.backend = 'gpu';
opts.gpuIndex = 1;
[Y,stats,info] = mc_run(model,P,opts);
assert(max(abs(Y-Yref),[],'all') < 1e-10);
disp(stats);
~~~

Each row of P is one realization; its two columns are thermal capacitance C and conductance G. Y is N-by-9 terminal temperatures. These artificial uniform inputs are for benchmarking, not calibrated greenhouse parameters.

After building PTX, set opts.backend = 'ptx' for one selected GPU, or 'multiptx' for two devices. GPU indices are MATLAB's one-based indices. For multiptx use opts.gpuIndices = [1 2] and opts.split = 0.72 only if device order and relative throughput match the tested server. Keep double as the initial reference; verify single for the chosen physical quantities before use.

~~~matlab
opts.backend = 'ptx';
opts.precision = 'double';
opts.ptxThreads = 128;
[Y,stats,info] = mc_run(model,P,opts);
conv = mc_convergence(Y,[200 1000 1500 5000 10000 N]);
disp(conv(conv.Output == 5,:));
~~~

For an end-to-end demonstration, run demo_study_v09 from matlab/ after building PTX. It uses a pilot to select a backend, writes a checkpoint and stores input, results, convergence and calibration tables. A small workload can correctly select CPU due to initialization cost. See [API reference](api_reference.md) for timing boundaries.

## Persistent Multi-GPU execution (v1.3.0)

~~~matlab
model = model_rk4nine('fma');
[profile,splitProfile] = mc_profile_maxwell_v130();

opts = struct('backend','multiptx', ...
    'precision','double', ...
    'gpuIndices',[1 2], ...
    'batchSize',500000, ...
    'ptxThreads',128, ...
    'split','auto', ...
    'splitProfile',splitProfile, ...
    'poolMode','reuse');

[Y,stats,info] = mc_run(model,P,opts);
[Y2,stats2,info2] = mc_run(model,P,opts);

delete(gcp('nocreate'));
~~~

These parameters are experimentally calibrated for the named
M6000/M4000 FP64 FMA benchmark and are not universal defaults.
