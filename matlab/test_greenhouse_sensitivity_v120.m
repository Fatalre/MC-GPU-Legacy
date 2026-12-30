function test_greenhouse_sensitivity_v120(refRoot,outDir)

if ~isfolder(outDir)
    mkdir(outDir);
end

C = greenhouse_sensitivity_context_v120(refRoot);

fprintf('\n========== GREENHOUSE GSA PREFLIGHT ==========\n');

disp(C.spec.specification);

fprintf('Model states: 9\n');
fprintf('Physical parameters: 31\n');
fprintf('Independent groups: %d\n',C.D);
fprintf('Quantities of interest: %d\n',C.Q);

fprintf('RK4 step: %.6f s\n',C.h);

seeds = [31001 31002 31003];

rows = {};

%% Historical parameter transformation regression

for seed = seeds

    base = fullfile(refRoot, ...
        'mc_candidate17_v10', ...
        sprintf('seed_%d',seed));

    A = load(fullfile(base,'inputs.mat'));

    B = load(fullfile(base,'mc_results.mat'), ...
        'P','Q','Qinputs','energyClosure','finite');

    [P,X] = greenhouse_sensitivity_parameters_v120( ...
        A.random01,C);

    assert(isequal(P,A.P));

    assert(isequal(P,B.P));

    assert(isequal(X,A.Qinputs));

    assert(isequal(X,B.Qinputs));

    assert(isequal(A.U,C.U));

    assert(isequal(A.x0,C.x0));

    assert(A.Ts==C.Ts);

    assert(A.h==C.h);

    assert(A.startRow==C.startRow);

    assert(all(B.finite));

    assert(all(isfinite(B.Q),'all'));

    assert(all(isfinite(B.energyClosure)));

    assert(all(B.energyClosure>=0 & ...
        B.energyClosure<=1e-3));

    fprintf('Historical seed %d: %d realizations PASS\n', ...
        seed,size(P,1));

    rows(end+1,:) = {
        seed,size(P,1), ...
        max(abs(P-A.P),[],'all'), ...
        max(abs(X-A.Qinputs),[],'all'),true
    };

end

historical = cell2table(rows,'VariableNames',{
    'Seed','N','ParameterError','GroupError','Passed'
});

assert(sum(historical.N)==30000);

%% Test original stress scenarios

base = fullfile(refRoot,'uq_candidate17');

V = load(fullfile(base,'qoi_gpu_verification.mat'), ...
    'P','Qcpu','Qref','tolCPU','tolRef');

d = gpuDevice(C.gpuIndex);

assert(contains(d.Name,'M6000'));

fprintf('\nGPU: %s\n',d.Name);

gpuRows = {};

for variant = ["strict","fma"]

    [Q,E] = greenhouse_qoi_ptx( ...
        V.P,C.U,C.x0,C.Ts,C.h,C.startRow,variant);

    cpuError = max(abs(Q-V.Qcpu),[],1);

    refError = max(abs(Q-V.Qref),[],1);

    assert(all(cpuError<=C.tolCPU));

    assert(all(refError<=C.tolRef));

    assert(all(E.Finite));

    assert(all(E.EnergyClosure>=0 & ...
        E.EnergyClosure<=1e-3));

    fprintf('%s | Stress scenarios: %d PASS\n', ...
        variant,size(Q,1));

    fprintf('Maximum CPU error: %.12e\n', ...
        max(cpuError));

    gpuRows(end+1,:) = {
        char(variant),size(Q,1), ...
        max(cpuError),max(refError), ...
        max(E.EnergyClosure),true
    };

end

gpu = cell2table(gpuRows,'VariableNames',{
    'Variant','N','MaxCPUError','MaxRefError', ...
    'MaxEnergyClosure','Passed'
});

%% Historical ordinary MC GPU regression

B = load(fullfile(refRoot, ...
    'mc_candidate17_v10', ...
    'seed_31001','mc_results.mat'), ...
    'P','Q','energyClosure');

n = 128;

[Q,E] = greenhouse_qoi_ptx( ...
    B.P(1:n,:),C.U,C.x0,C.Ts,C.h, ...
    C.startRow,C.variant);

historicalError = max(abs(Q-B.Q(1:n,:)),[],1);

assert(all(historicalError<=C.tolCPU));

assert(all(E.Finite));

assert(all(E.EnergyClosure>=0 & ...
    E.EnergyClosure<=1e-3));

fprintf('\nHistorical GPU regression error: %.12e\n', ...
    max(historicalError));

%% Save evidence

disp(historical);

disp(gpu);

writetable(historical,fullfile(outDir, ...
    'greenhouse_historical_inputs.csv'));

writetable(gpu,fullfile(outDir, ...
    'greenhouse_gpu_regression.csv'));

save(fullfile(outDir,'greenhouse_preflight.mat'), ...
    'C','historical','gpu', ...
    'historicalError','-v7.3');

fprintf('\nALL GREENHOUSE SENSITIVITY PREFLIGHT TESTS PASSED\n');

end
