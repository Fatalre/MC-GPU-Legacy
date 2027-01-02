function benchmark_performance_baseline_v130(repoRoot,outDir)
%BENCHMARK_PERFORMANCE_BASELINE_V130 Frozen v1.2.0 benchmark.

addpath(fullfile(repoRoot,'matlab'),'-begin');

assert(strcmp(which('mc_run'), ...
    fullfile(repoRoot,'matlab','mc_run.m')));

assert(strcmp(which('model_rk4nine'), ...
    fullfile(repoRoot,'matlab','model_rk4nine.m')));

assert(strcmp(strtrim(fileread( ...
    fullfile(repoRoot,'VERSION'))),'1.2.0'));

assert(gpuDeviceCount>=2);

assert(isempty(gcp('nocreate')), ...
    'Close the existing parallel pool first.');

if ~isfolder(outDir)
    mkdir(outDir);
end

%% Configuration

sizes = [1000 10000 100000 1000000];

repeats = 3;

seed = 42;

tol = 1e-10;

batchSize = 100000;

threads = 128;

split = 0.72;

stream = RandStream('mt19937ar','Seed',seed);

U = rand(stream,2,max(sizes)).';

P = [
    20000+30000*U(:,1), ...
    4+8*U(:,2)
];

strict = model_rk4nine('strict');

fma = model_rk4nine('fma');

devices = strings(1,2);

for j = 1:2

    d = gpuDevice(j);

    devices(j) = string(d.Name);

end

fprintf('\n========== V1.2.0 PERFORMANCE BASELINE ==========\n');

fprintf('Frozen repository: %s\n',repoRoot);

fprintf('FP64 tolerance: %.12e K\n',tol);

fprintf('Devices: %s | %s\n',devices(1),devices(2));

fprintf('Sample sizes:\n');

disp(sizes);

%% Fixed configurations

configs = {
    'CPU','cpu','strict',1
    'GPU1-arrayfun','gpu','strict',1
    'GPU2-arrayfun','gpu','strict',2
    'GPU1-PTX-strict','ptx','strict',1
    'GPU2-PTX-strict','ptx','strict',2
    'GPU1-PTX-FMA','ptx','fma',1
    'GPU2-PTX-FMA','ptx','fma',2
    'Dual-arrayfun','multigpu','strict',1
    'Dual-PTX-strict','multiptx','strict',1
    'Dual-PTX-FMA','multiptx','fma',1
};

rows = {};
raw = {};

%% Benchmark

for N = sizes

    fprintf('\n========== N=%d ==========\n',N);

    p = P(1:N,:);

    Yref = [];

    for c = 1:size(configs,1)

        label = configs{c,1};
        backend = configs{c,2};
        variant = configs{c,3};
        deviceID = configs{c,4};

        if strcmp(variant,'strict')
            model = strict;
        else
            model = fma;
        end

        opts = struct( ...
            'backend',backend, ...
            'precision','double', ...
            'gpuIndex',deviceID, ...
            'gpuIndices',[1 2], ...
            'split',split, ...
            'batchSize',batchSize, ...
            'checkpointDir','', ...
            'ptxThreads',threads);

        fprintf('\n---------- %s ----------\n',label);

        %% Warm-up

        timer = tic;

        [Y,~,infoWarm] = mc_run(model,p,opts);

        warmSeconds = toc(timer);

        assert(isa(Y,'double'));
        assert(isequal(size(Y),[N 9]));
        assert(all(isfinite(Y),'all'));

        if c==1
            Yref = Y;
        end

        errWarm = max(abs(Y-Yref),[],'all');

        assert(errWarm<=tol);

        %% Timed repetitions

        wall = zeros(repeats,1);

        engineCompute = zeros(repeats,1);

        engineWall = zeros(repeats,1);

        errors = zeros(repeats,1);

        for r = 1:repeats

            assert(isempty(gcp('nocreate')));

            timer = tic;

            [Y,~,info] = mc_run(model,p,opts);

            wall(r) = toc(timer);

            engineCompute(r) = info.computeSeconds;

            engineWall(r) = info.wallSeconds;

            assert(isa(Y,'double'));

            assert(isequal(size(Y),size(Yref)));

            assert(all(isfinite(Y),'all'));

            errors(r) = max(abs(Y-Yref),[],'all');

            assert(errors(r)<=tol, ...
                'FP64 numerical comparison failed.');

            fprintf(['Repeat %d | Total: %.6f s | ' ...
                'Engine compute: %.6f s | ' ...
                'Error: %.12e K\n'], ...
                r,wall(r),engineCompute(r),errors(r));

        end

        totalMedian = median(wall);

        rows(end+1,:) = {
            N,label,backend,variant,deviceID, ...
            warmSeconds,totalMedian, ...
            min(wall),max(wall), ...
            median(engineCompute), ...
            median(engineWall), ...
            N/totalMedian, ...
            max([errWarm;errors]),true
        };

        raw{end+1,1} = struct( ...
            'N',N, ...
            'Label',label, ...
            'Options',opts, ...
            'Variant',variant, ...
            'WarmSeconds',warmSeconds, ...
            'WarmInfo',infoWarm, ...
            'WallSeconds',wall, ...
            'EngineComputeSeconds',engineCompute, ...
            'EngineWallSeconds',engineWall, ...
            'Errors',errors);

        %% Preserve partial benchmark results

        results = buildResults(rows);

        writetable(results,fullfile(outDir, ...
            'performance_baseline_partial.csv'));

        save(fullfile(outDir, ...
            'performance_baseline_partial.mat'), ...
            'results','raw','sizes','seed', ...
            'tol','repeats','devices','-v7.3');

    end

    %% Preserve numerical reference independently

    save(fullfile(outDir, ...
        sprintf('fp64_reference_N%d.mat',N)), ...
        'p','Yref','seed','tol','-v7.3');

end

%% Final results

results = buildResults(rows);

results.SpeedupVsCPU = nan(height(results),1);

for N = sizes

    idx = results.N==N;

    cpu = idx & strcmp(results.Configuration,'CPU');

    assert(nnz(cpu)==1);

    results.SpeedupVsCPU(idx) = ...
        results.MedianWall_s(cpu)./ ...
        results.MedianWall_s(idx);

end

disp(results);

fprintf('\n========== BEST CONFIGURATIONS ==========\n');

for N = sizes

    T = results(results.N==N,:);

    T = sortrows(T,'MedianWall_s');

    disp(T(1,:));

end

writetable(results,fullfile(outDir, ...
    'performance_baseline_v130.csv'));

save(fullfile(outDir, ...
    'performance_baseline_v130.mat'), ...
    'results','raw','sizes','seed','tol', ...
    'repeats','devices','configs', ...
    'batchSize','threads','split','-v7.3');

assert(height(results)==40);

assert(all(results.Passed));

assert(all(results.MaxError_K<=tol));

fprintf('\nVerified configurations: %d/%d\n', ...
    nnz(results.Passed),height(results));

fprintf('Maximum FP64 error: %.12e K\n', ...
    max(results.MaxError_K));

fprintf('\nALL PERFORMANCE BASELINE TESTS PASSED\n');

end


function results = buildResults(rows)

results = cell2table(rows,'VariableNames',{
    'N'
    'Configuration'
    'Backend'
    'Variant'
    'GPUIndex'
    'Warmup_s'
    'MedianWall_s'
    'MinWall_s'
    'MaxWall_s'
    'MedianEngineCompute_s'
    'MedianEngineWall_s'
    'SamplesPerSecond'
    'MaxError_K'
    'Passed'
});

end
