function benchmark_greenhouse_fp32_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

R = load(fullfile(refRoot, ...
    'numerical_candidate17','numerical_results.mat'));

N = 10000;
repeats = 3;
h = R.selectedStep;

tol = 0.005;

P = repmat(F.p.',N,1);

% Deterministic numerical verification ensemble

P(:,4) = P(:,4).*linspace(0.99,1.01,N).';

P(:,10) = P(:,10).*linspace(1.01,0.99,N).';

cases = {
    'Train',F.Ue,F.x0,F.TsTrain;
    'Validation',F.Uv,F.x0v,F.TsValidation
};

rows = {};

for c = 1:2

    name = cases{c,1};
    U = cases{c,2};
    x0 = cases{c,3};
    Ts = cases{c,4};

    fprintf('\n========== %s ==========\n',name);

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        fprintf('\nGPU: %s\n',d.Name);

        fprintf('Realizations: %d\n',N);

        [t64,X64,Y64] = measure( ...
            @() greenhouse_rk4_gpu64( ...
            P,U,x0,Ts,h),repeats);

        [t32,X32,Y32] = measure( ...
            @() greenhouse_rk4_gpu32( ...
            P,U,x0,Ts,h),repeats);

        assert(isa(X32,'single'));

        X32 = double(X32);
        Y32 = double(Y32);

        stateError = max(abs(X32-X64),[],'all');

        outputError = max(abs(Y32-Y64),[],'all');

        mu64 = mean(Y64,1);
        mu32 = mean(Y32,1);

        sd64 = std(Y64,0,1);
        sd32 = std(Y32,0,1);

        q64 = prctile(Y64,[2.5 50 97.5],1);
        q32 = prctile(Y32,[2.5 50 97.5],1);

        meanError = max(abs(mu64-mu32));

        stdError = max(abs(sd64-sd32));

        quantileError = max(abs(q64-q32),[],'all');

        %% Physical phase threshold

        phase64 = X64(:,7)>=P(:,11);
        phase32 = X32(:,7)>=P(:,11);

        phaseMismatch = nnz(phase64~=phase32);

        phaseOutside = nnz( ...
            (phase64~=phase32) & ...
            abs(X64(:,7)-P(:,11))>tol);

        %% Synthetic threshold stress test
        % Not a scientific decision threshold.

        threshold = median(X64(:,7));

        test64 = X64(:,7)>=threshold;
        test32 = X32(:,7)>=threshold;

        stressMismatch = nnz(test64~=test32);

        stressOutside = nnz( ...
            (test64~=test32) & ...
            abs(X64(:,7)-threshold)>tol);

        fprintf('FP64 time: %.6f s\n',t64);

        fprintf('FP32 time: %.6f s\n',t32);

        fprintf('FP32 vs FP64 speedup: %.3fx\n',t64/t32);

        fprintf('State error: %.12e K\n',stateError);

        fprintf('Output error: %.12e K\n',outputError);

        fprintf('Mean error: %.12e K\n',meanError);

        fprintf('STD error: %.12e K\n',stdError);

        fprintf('Quantile error: %.12e K\n',quantileError);

        fprintf('Phase mismatches: %d\n',phaseMismatch);

        fprintf('Stress threshold mismatches: %d\n', ...
            stressMismatch);

        fprintf('Stress mismatches outside band: %d\n', ...
            stressOutside);

        passed = ...
            stateError<=tol && ...
            outputError<=tol && ...
            meanError<=tol && ...
            stdError<=tol && ...
            quantileError<=tol && ...
            phaseOutside==0 && ...
            stressOutside==0;

        rows(end+1,:) = {
            name,d.Name,N,t64,t32,t64/t32, ...
            stateError,outputError,meanError, ...
            stdError,quantileError, ...
            phaseMismatch,phaseOutside, ...
            stressMismatch,stressOutside,passed};

    end

end

results = cell2table(rows,'VariableNames',{
    'Case','GPU','N','FP64_s','FP32_s', ...
    'Precision_Speedup','StateError_K', ...
    'OutputError_K','MeanError_K','StdError_K', ...
    'QuantileError_K','PhaseMismatches', ...
    'PhaseOutsideBand','StressMismatches', ...
    'StressOutsideBand','Passed'});

disp(results);

outDir = fullfile(refRoot,'gpu_candidate17');

writetable(results,fullfile(outDir, ...
    'benchmark_greenhouse_fp32.csv'));

save(fullfile(outDir,'benchmark_greenhouse_fp32.mat'), ...
    'results','P','N','h','tol','repeats');

assert(all(results.Passed));

fprintf('\nALL FP32 STATISTICAL TESTS PASSED\n');

end


function [seconds,X,Y] = measure(fun,repeats)

[X,Y] = fun();

times = zeros(repeats,1);

for i = 1:repeats

    timer = tic;

    [X,Y] = fun();

    times(i) = toc(timer);

end

seconds = median(times);

end
