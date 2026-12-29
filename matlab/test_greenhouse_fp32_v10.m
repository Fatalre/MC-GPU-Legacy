function test_greenhouse_fp32_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

V = load(fullfile(refRoot,'gpu_candidate17', ...
    'gpu_fp64_trajectory_verification.mat'));

P = V.P;
h = V.h;

% Preliminary numerical error budget.
% Not a final experimental accuracy requirement.
tolPrecision = 0.005;
tolTotal = 0.01;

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

    n = size(U,1);

    fprintf('\n========== %s ==========\n',name);

    Pexpanded = repelem(P,n,1);

    stopRows = repmat((1:n).',size(P,1),1);

    ref = V.trajectories{c};

    X64 = ref.Xcpu;
    Y64 = ref.Ycpu;

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        fprintf('\nGPU: %s\n',d.Name);

        [X32,Y32] = greenhouse_rk4_gpu32( ...
            Pexpanded,U,x0,Ts,h,stopRows);

        assert(isa(X32,'single'));
        assert(isa(Y32,'single'));

        X32 = double(X32);
        Y32 = double(Y32);

        stateError = max(abs(X32-X64),[],'all');

        outputError = max(abs(Y32-Y64),[],'all');

        totalError = max(abs( ...
            X32-ref.Xadaptive),[],'all');

        perState = max(abs(X32-X64),[],1);

        perOutput = max(abs(Y32-Y64),[],1);

        passed = ...
            stateError<=tolPrecision && ...
            outputError<=tolPrecision && ...
            totalError<=tolTotal;

        fprintf('FP32-FP64 state error: %.12e K\n', ...
            stateError);

        fprintf('FP32-FP64 output error: %.12e K\n', ...
            outputError);

        fprintf('FP32-ode15s error: %.12e K\n', ...
            totalError);

        fprintf('Maximum error by state:\n');
        disp(perState);

        fprintf('Maximum error by output:\n');
        disp(perOutput);

        %% Phase threshold classification

        ambiguous = abs(X64(:,7)-P(1,11)) ...
            <=tolPrecision;

        phase64 = X64(:,7)>=P(1,11);
        phase32 = X32(:,7)>=P(1,11);

        mismatches = nnz(phase64~=phase32);

        outsideBand = nnz( ...
            (phase64~=phase32) & ~ambiguous);

        fprintf('Phase threshold mismatches: %d\n', ...
            mismatches);

        fprintf('Mismatches outside tolerance band: %d\n', ...
            outsideBand);

        passed = passed && outsideBand==0;

        fprintf('FP32 accuracy test: %d\n',passed);

        rows(end+1,:) = {
            name,d.Name,h,stateError,outputError, ...
            totalError,mismatches,outsideBand,passed};

    end

end

results = cell2table(rows,'VariableNames',{
    'Case','GPU','Step_s','StateError_K', ...
    'OutputError_K','AdaptiveError_K', ...
    'PhaseMismatches','OutsideToleranceBand','Passed'});

disp(results);

outDir = fullfile(refRoot,'gpu_candidate17');

writetable(results,fullfile(outDir, ...
    'fp32_trajectory_verification.csv'));

save(fullfile(outDir, ...
    'fp32_trajectory_verification.mat'), ...
    'results','tolPrecision','tolTotal','P','h');

assert(all(results.Passed), ...
    'FP32 numerical acceptance criteria not met.');

fprintf('\nALL FP32 TRAJECTORY TESTS PASSED\n');

end
