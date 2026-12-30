function test_greenhouse_qoi_multigpu_v10(refRoot)

outDir = fullfile(refRoot,'uq_candidate17');

D = load(fullfile(outDir, ...
    'uq_domain_verification.mat'));

R = load(fullfile(outDir, ...
    'physical_refinement.mat'));

V = load(fullfile(outDir, ...
    'qoi_gpu_verification.mat'));

outFile = fullfile(outDir,'qoi_multigpu_verification.mat');

assert(~isfile(outFile), ...
    'Multi-GPU verification already exists.');

U = R.U;
x0 = R.x0;
Ts = R.Ts;

h = D.selectedStep;

startRow = V.startRow;

variant = 'fma';

tolCPU = V.tolCPU;

%% Start two process workers

pool = gcp('nocreate');

if isempty(pool)

    pool = parpool('Processes',2);

end

assert(pool.NumWorkers==2);

%% Deterministic calibration workload

repetitions = 20;

P = repmat(D.P,repetitions,1);

Qexpected = repmat(V.Qcpu,repetitions,1);

N = size(P,1);

fprintf('\n========== MULTI-GPU QOI CALIBRATION ==========\n');

fprintf('Deterministic realizations: %d\n',N);

singleTimes = zeros(2,1);
singleOutputs = cell(2,1);

for deviceID = 1:2

    d = gpuDevice(deviceID);

    fprintf('\n========== %s ==========\n',d.Name);

    % Warm-up, excluded from measurements

    greenhouse_qoi_ptx( ...
        P,U,x0,Ts,h,startRow,variant);

    times = zeros(3,1);

    for repeat = 1:3

        timer = tic;

        [Q,diag] = greenhouse_qoi_ptx( ...
            P,U,x0,Ts,h,startRow,variant);

        wait(d);

        times(repeat) = toc(timer);

        assert(all(diag.Finite));

        assert(all(diag.EnergyClosure<=1e-3));

        assert(all(abs(Q-Qexpected)<=tolCPU,'all'));

    end

    singleTimes(deviceID) = median(times);

    singleOutputs{deviceID} = Q;

    fprintf('Median time: %.6f s\n', ...
        singleTimes(deviceID));

    fprintf('Realizations per second: %.6f\n', ...
        N/singleTimes(deviceID));

end

%% Calculate proportional workload split

rates = N./singleTimes;

optimalSplit = rates(1)/sum(rates);

fprintf('\n========== CALIBRATED LOAD SPLIT ==========\n');

fprintf('M6000 fraction: %.6f\n',optimalSplit);

fprintf('M4000 fraction: %.6f\n',1-optimalSplit);

%% Compare default and measured workload distribution

splits = unique([0.5 0.72 optimalSplit]);

rows = {};

for split = splits

    fprintf('\n========== SPLIT %.6f ==========\n',split);

    [Q,diag,info] = greenhouse_qoi_multigpu( ...
        P,U,x0,Ts,h,startRow,variant,split);

    % The first call warms up both worker GPU contexts.

    times = zeros(3,1);

    maxError = 0;

    maxEnergyClosure = 0;

    for repeat = 1:3

        timer = tic;

        [Q,diag,info] = greenhouse_qoi_multigpu( ...
            P,U,x0,Ts,h,startRow,variant,split);

        times(repeat) = toc(timer);

        err = abs(Q-Qexpected);

        maxError = max(maxError,max(err,[],'all'));

        maxEnergyClosure = max( ...
            maxEnergyClosure,max(diag.EnergyClosure));

        assert(all(diag.Finite));

        assert(all(diag.EnergyClosure<=1e-3));

        assert(all(err<=tolCPU,'all'));

        assert(all(abs(Q-singleOutputs{1}) ...
            <=tolCPU,'all'));

    end

    tDual = median(times);

    disp(struct2table(info.Workers));

    fprintf('Dual GPU median: %.6f s\n',tDual);

    fprintf('Speedup vs M6000: %.6fx\n', ...
        singleTimes(1)/tDual);

    fprintf('Speedup vs M4000: %.6fx\n', ...
        singleTimes(2)/tDual);

    fprintf('Maximum CPU-GPU QoI difference: %.12e\n', ...
        maxError);

    fprintf('Maximum relative energy closure: %.12e\n', ...
        maxEnergyClosure);

    rows(end+1,:) = {
        N,split,info.M6000Fraction, ...
        singleTimes(1),singleTimes(2), ...
        tDual,singleTimes(1)/tDual, ...
        singleTimes(2)/tDual,maxError, ...
        maxEnergyClosure,true
    };

end

results = cell2table(rows,'VariableNames',{
    'N','RequestedSplit','ActualSplit', ...
    'M6000_s','M4000_s','DualGPU_s', ...
    'Speedup_M6000','Speedup_M4000', ...
    'MaxQoIDifference','MaxEnergyClosure','Passed'});

[~,best] = min(results.DualGPU_s);

bestSplit = results.ActualSplit(best);

fprintf('\n========== MULTI-GPU RESULTS ==========\n');

disp(results);

fprintf('Fastest tested Multi-GPU split: %.6f\n',bestSplit);

if results.DualGPU_s(best)<singleTimes(1)

    selectedBackend = 'multiptx';

else

    selectedBackend = 'ptx';

end

fprintf('Preferred backend for N=%d: %s\n', ...
    N,selectedBackend);

%% Preserve verification evidence

save(outFile, ...
    'P','Qexpected','singleTimes', ...
    'rates','splits','optimalSplit', ...
    'bestSplit','selectedBackend', ...
    'results','N','h','variant', ...
    '-v7.3');

writetable(results,fullfile(outDir, ...
    'qoi_multigpu_verification.csv'));

fprintf('\nALL MULTI-GPU QOI TESTS PASSED\n');

end
