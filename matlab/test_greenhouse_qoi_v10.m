function test_greenhouse_qoi_v10(refRoot)

outDir = fullfile(refRoot,'uq_candidate17');

D = load(fullfile(outDir, ...
    'uq_domain_verification.mat'));

R = load(fullfile(outDir, ...
    'physical_refinement.mat'));

V = load(fullfile(outDir, ...
    'temporal_validation.mat'));

S = load(fullfile(outDir, ...
    'uq_specification.mat'));

outFile = fullfile(outDir,'qoi_gpu_verification.mat');

assert(~isfile(outFile), ...
    'QoI verification already exists.');

P = D.P;

U = R.U;

x0 = R.x0;

Ts = R.Ts;

h = D.selectedStep;

N = size(P,1);

startRow = V.idxHoldout(1);

assert(isequal(V.idxHoldout(:), ...
    (startRow:size(U,1)).'));

Qcpu = zeros(N,8);
Qref = zeros(N,8);

%% CPU QoIs from complete trajectories

for i = 1:N

    C = load(fullfile(outDir, ...
        'domain_checkpoints', ...
        sprintf('case_%03d.mat',i)));

    assert(isequal(C.p,P(i,:).'));

    stepID = find(C.stepSizes==h,1);

    assert(~isempty(stepID));

    T = C.trajectories{stepID};

    Qcpu(i,:) = calculateQoI( ...
        T.Z,T.Y,C.p,startRow,Ts);

    Qref(i,:) = calculateQoI( ...
        C.Zref,C.Yref,C.p,startRow,Ts);

end

%% Numerical acceptance thresholds

% GPU versus same-step CPU RK4.

tolCPU = [
    1e-8 1e-8 1e-8 1e-8 ...
    1e-7 1e-7 1e-7 1e-10
];

% GPU versus adaptive reference.
% Allow one grid interval for the phase-duration QoI.

tolRef = [
    0.01 0.01 0.01 0.01 ...
    0.1 0.1 0.1 Ts/3600+1e-10
];

fprintf('\n========== GPU QOI VERIFICATION ==========\n');

fprintf('Stress cases: %d\n',N);

fprintf('RK4 step: %.6f s\n',h);

fprintf('Day 2 begins at row: %d\n',startRow);

rows = {};
raw = {};

for deviceID = 1:gpuDeviceCount

    d = gpuDevice(deviceID);

    fprintf('\n========== %s ==========\n',d.Name);

    for variant = ["strict","fma"]

        timer = tic;

        [Q,diag] = greenhouse_qoi_ptx( ...
            P,U,x0,Ts,h,startRow,variant);

        elapsed = toc(timer);

        errCPU = abs(Q-Qcpu);
        errRef = abs(Q-Qref);

        passed = diag.Finite & ...
            all(errCPU<=tolCPU,2) & ...
            all(errRef<=tolRef,2) & ...
            diag.EnergyClosure<=1e-3;

        errors = table( ...
            S.qoiNames(:), ...
            S.qoiUnits(:), ...
            max(errCPU,[],1).', ...
            max(errRef,[],1).', ...
            tolCPU.',tolRef.', ...
            'VariableNames',{
            'QoI','Unit','CPU_Error', ...
            'Reference_Error','CPU_Tol','Ref_Tol'});

        fprintf('\nVariant: %s\n',variant);

        fprintf('Execution time: %.6f s\n',elapsed);

        disp(errors);

        fprintf('Maximum relative energy closure: %.12e\n', ...
            max(diag.EnergyClosure));

        fprintf('Passed cases: %d/%d\n', ...
            nnz(passed),N);

        if any(~passed)

            fprintf('Failed scenarios:\n');

            disp(D.labels(~passed));

        end

        rows(end+1,:) = {
            d.Name,char(variant), ...
            elapsed,N,nnz(passed), ...
            max(diag.EnergyClosure), ...
            all(passed)
        };

        raw{end+1,1} = struct( ...
            'GPU',d.Name, ...
            'Variant',char(variant), ...
            'Q',Q, ...
            'Diagnostics',diag, ...
            'Errors',errors, ...
            'Passed',passed);

    end

end

results = cell2table(rows,'VariableNames',{
    'GPU','Variant','Time_s','Cases', ...
    'PassedCases','MaxEnergyClosure','AllPassed'});

disp(results);

fprintf('TOTAL QOI CASES PASSED: %d/%d\n', ...
    sum(results.PassedCases),sum(results.Cases));

save(outFile, ...
    'P','Qcpu','Qref','h','startRow', ...
    'tolCPU','tolRef','results','raw','-v7.3');

writetable(results,fullfile(outDir, ...
    'qoi_gpu_verification.csv'));

fprintf('\nQOI GPU VERIFICATION COMPLETED\n');

end


function Q = calculateQoI(Z,Y,p,startRow,Ts)

idx = startRow:size(Z,1);

Tair = Y(idx,1);
Tpcm = Y(idx,2);

deltaPCM = Z(idx,10)-Z(startRow,10);

deltaGravel = ...
    (Z(idx,3:6)-Z(startRow,3:6))*p(13:16);

phase = Z(idx,7);

duration = sum( ...
    phase(1:end-1)>=35 & ...
    phase(1:end-1)<=40)*Ts/3600;

Q = [
    min(Tair)
    max(Tair)
    max(Tair)-min(Tair)
    max(Tpcm)
    max(deltaPCM)/1000
    max(deltaGravel)/1000
    deltaGravel(end)/1000
    duration
].';

end
