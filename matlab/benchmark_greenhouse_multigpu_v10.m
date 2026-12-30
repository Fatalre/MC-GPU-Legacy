function benchmark_greenhouse_multigpu_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

R = load(fullfile(refRoot, ...
    'numerical_candidate17','numerical_results.mat'));

V = load(fullfile(refRoot,'gpu_candidate17', ...
    'gpu_fp64_trajectory_verification.mat'));

h = R.selectedStep;

tol = 1e-9;

assert(gpuDeviceCount>=2);

pool = gcp('nocreate');

if isempty(pool)
    pool = parpool('Processes',2);
end

assert(pool.NumWorkers==2);

addAttachedFiles(pool, ...
    {which('greenhouse_rk4_gpu64')});

spmd

    d = gpuDevice(spmdIndex);

    fprintf('Worker %d: %s\n',spmdIndex,d.Name);

end

fprintf('\n========== REGRESSION TEST ==========\n');

cases = {
    F.Ue,F.x0,F.TsTrain;
    F.Uv,F.x0v,F.TsValidation
};

for c = 1:2

    U = cases{c,1};
    x0 = cases{c,2};
    Ts = cases{c,3};

    n = size(U,1);

    ids = n:n:n*size(V.P,1);

    ref = V.trajectories{c};

    Xref = ref.Xcpu(ids,:);
    Yref = ref.Ycpu(ids,:);

    [X,Y] = greenhouse_rk4_cpu64( ...
        V.P,U,x0,Ts,h);

    errCPU = max([ ...
        max(abs(X-Xref),[],'all'), ...
        max(abs(Y-Yref),[],'all')]);

    assert(errCPU<=tol);

    [X,Y] = greenhouse_rk4_multigpu64( ...
        V.P,U,x0,Ts,h,0.72);

    errDual = max([ ...
        max(abs(X-Xref),[],'all'), ...
        max(abs(Y-Yref),[],'all')]);

    assert(errDual<=tol);

    fprintf('Case %d CPU vectorized error: %.12e K\n', ...
        c,errCPU);

    fprintf('Case %d Multi-GPU error: %.12e K\n', ...
        c,errDual);

end

fprintf('\nALL ENDPOINT REGRESSION TESTS PASSED\n');

%% Benchmark

U = F.Ue;
x0 = F.x0;
Ts = F.TsTrain;

sizes = [1000 10000 50000];

repeats = 3;

rows = {};

for N = sizes

    fprintf('\n========== N = %d ==========\n',N);

    P = repmat(F.p.',N,1);

    % Deterministic verification workload, not scientific UQ

    P(:,4) = P(:,4).*linspace(0.99,1.01,N).';

    P(:,10) = P(:,10).*linspace(1.01,0.99,N).';

    %% CPU

    [tCPU,Xref,Yref] = measure( ...
        @() greenhouse_rk4_cpu64(P,U,x0,Ts,h), ...
        repeats);

    fprintf('CPU FP64: %.6f s\n',tCPU);

    %% GPU 1

    d1 = gpuDevice(1);

    [t1,X,Y] = measure( ...
        @() greenhouse_rk4_gpu64(P,U,x0,Ts,h), ...
        repeats);

    e1 = compare(X,Y,Xref,Yref,tol);

    fprintf('%s FP64: %.6f s\n',d1.Name,t1);

    fprintf('Speedup vs CPU: %.3fx\n',tCPU/t1);

    %% GPU 2

    d2 = gpuDevice(2);

    [t2,X,Y] = measure( ...
        @() greenhouse_rk4_gpu64(P,U,x0,Ts,h), ...
        repeats);

    e2 = compare(X,Y,Xref,Yref,tol);

    fprintf('%s FP64: %.6f s\n',d2.Name,t2);

    fprintf('Speedup vs CPU: %.3fx\n',tCPU/t2);

    %% Equal split

    [tEqual,X,Y] = measure( ...
        @() greenhouse_rk4_multigpu64( ...
        P,U,x0,Ts,h,0.5),repeats);

    eEqual = compare(X,Y,Xref,Yref,tol);

    fprintf('Multi-GPU 50/50: %.6f s\n',tEqual);

    %% Calibrated split

    split = t2/(t1+t2);

    split = min(0.95,max(0.05,split));

    [tDual,X,Y] = measure( ...
        @() greenhouse_rk4_multigpu64( ...
        P,U,x0,Ts,h,split),repeats);

    eDual = compare(X,Y,Xref,Yref,tol);

    fprintf('Calibrated split: %.2f / %.2f %%\n', ...
        100*split,100*(1-split));

    fprintf('Calibrated Multi-GPU: %.6f s\n',tDual);

    fprintf('Speedup vs CPU: %.3fx\n',tCPU/tDual);

    fprintf('Speedup vs fastest GPU: %.3fx\n', ...
        min(t1,t2)/tDual);

    fprintf('Throughput: %.2f realizations/s\n',N/tDual);

    fprintf('Maximum CPU-GPU error: %.12e K\n', ...
        max([e1,e2,eEqual,eDual]));

    rows(end+1,:) = {
        N,h,repeats,tCPU,t1,t2,tEqual,split,tDual, ...
        tCPU/tDual,min(t1,t2)/tDual,N/tDual, ...
        max([e1,e2,eEqual,eDual]),true};

end

results = cell2table(rows,'VariableNames',{
    'N','Step_s','Repeats','CPU_s','M6000_s','M4000_s', ...
    'Dual_Equal_s','M6000_Fraction','Dual_Calibrated_s', ...
    'Speedup_CPU','Speedup_Fastest_GPU', ...
    'Realizations_per_s','Max_Error_K','Passed'});

disp(results);

outDir = fullfile(refRoot,'gpu_candidate17');

writetable(results,fullfile(outDir, ...
    'benchmark_greenhouse_multigpu_fp64.csv'));

save(fullfile(outDir, ...
    'benchmark_greenhouse_multigpu_fp64.mat'), ...
    'results','h','sizes','repeats','tol');

fprintf('\nALL GREENHOUSE MULTI-GPU FP64 TESTS PASSED\n');

end


function [seconds,X,Y] = measure(fun,repeats)

% Warm-up outside timed measurements

[X,Y] = fun();

times = zeros(repeats,1);

for i = 1:repeats

    timer = tic;

    [X,Y] = fun();

    times(i) = toc(timer);

end

seconds = median(times);

end


function err = compare(X,Y,Xref,Yref,tol)

err = max([ ...
    max(abs(X-Xref),[],'all'), ...
    max(abs(Y-Yref),[],'all')]);

assert(err<=tol, ...
    'Backend comparison failed: %.12e K',err);

end
