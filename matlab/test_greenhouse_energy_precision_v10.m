function test_greenhouse_energy_precision_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

V = load(fullfile(refRoot,'gpu_candidate17', ...
    'gpu_fp64_trajectory_verification.mat'));

P = V.P;
h = V.h;

cases = {
    'Train',F.Ue,F.x0,F.TsTrain;
    'Validation',F.Uv,F.x0v,F.TsValidation
};

tol64 = 1e-8;
tol32 = 1e-3;

rows = {};

for c = 1:2

    name = cases{c,1};
    U = cases{c,2};
    x0 = cases{c,3};
    Ts = cases{c,4};

    n = size(U,1);

    fprintf('\n========== %s ==========\n',name);

    Pe = repelem(P,n,1);

    stopRows = repmat((1:n).',size(P,1),1);

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        fprintf('\nGPU: %s\n',d.Name);

        [X64,Y64,E64] = greenhouse_rk4_gpu64_energy( ...
            Pe,U,x0,Ts,h,stopRows);

        [X32,Y32,E32] = greenhouse_rk4_gpu32_energy( ...
            Pe,U,x0,Ts,h,stopRows);

        assert(isa(X64,'double'));
        assert(isa(E64,'double'));
        assert(isa(X32,'single'));
        assert(isa(E32,'single'));

        assert(all(isfinite(E64),'all'));
        assert(all(isfinite(E32),'all'));

        X32 = double(X32);
        Y32 = double(Y32);
        E32 = double(E32);

        % Check that energy instrumentation has not
        % changed the verified FP64 solution.

        ref = V.trajectories{c};

        trajectoryError = max(abs( ...
            X64-ref.Xcpu),[],'all');

        assert(trajectoryError<=1e-9);

        assert(max(abs(Y64-ref.Ycpu),[],'all')<=1e-9);

        % Full-history energy throughput used as scale
        % for each corresponding trajectory.

        totals = max(1,abs(E64(n:n:end,3)));

        scale = repelem(totals,n,1);

        residual64 = energyResidual( ...
            X64,E64,Pe,x0);

        % Match the effective FP32 parameter and initial
        % condition representation when auditing closure.

        residual32 = energyResidual( ...
            X32,E32,double(single(Pe)), ...
            double(single(x0)));

        abs64 = max(abs(residual64));
        abs32 = max(abs(residual32));

        rel64 = max(abs(residual64)./scale);

        rel32 = max(abs(residual32)./scale);

        energyDifference = max( ...
            abs(E32-E64)./scale,[],'all');

        errT = max(abs(X32-X64),[],'all');

        errY = max(abs(Y32-Y64),[],'all');

        fprintf('FP64 energy residual: %.12e J\n',abs64);

        fprintf('FP32 energy residual: %.12e J\n',abs32);

        fprintf('FP64 relative residual: %.12e\n',rel64);

        fprintf('FP32 relative residual: %.12e\n',rel32);

        fprintf('FP32-FP64 energy difference: %.12e\n', ...
            energyDifference);

        fprintf('Maximum temperature difference: %.12e K\n', ...
            errT);

        fprintf('Maximum output difference: %.12e K\n',errY);

        passed = ...
            rel64<=tol64 && ...
            rel32<=tol32 && ...
            energyDifference<=tol32 && ...
            errT<=0.005 && ...
            errY<=0.005;

        fprintf('Energy accuracy test: %d\n',passed);

        rows(end+1,:) = {
            name,d.Name,h,abs64,abs32, ...
            rel64,rel32,energyDifference, ...
            errT,errY,passed};

    end

end

results = cell2table(rows,'VariableNames',{
    'Case','GPU','Step_s','FP64_Residual_J', ...
    'FP32_Residual_J','FP64_Relative', ...
    'FP32_Relative','Energy_Difference', ...
    'StateError_K','OutputError_K','Passed'});

disp(results);

outDir = fullfile(refRoot,'gpu_candidate17');

writetable(results,fullfile(outDir, ...
    'energy_precision_verification.csv'));

save(fullfile(outDir,'energy_precision_verification.mat'), ...
    'results','tol64','tol32','h','P');

assert(all(results.Passed), ...
    'Energy precision verification failed.');

fprintf('\nALL ENERGY PRECISION TESTS PASSED\n');

end


function residual = energyResidual(X,E,P,x0)

stateIdx = [1 3 4 5 6 9];

parameterIdx = [1 13 14 15 16 27];

x0 = x0(:).';

delta = X(:,stateIdx)-x0(stateIdx);

sensible = sum( ...
    delta.*P(:,parameterIdx),2);

residual = sensible+E(:,1)-E(:,2);

end
