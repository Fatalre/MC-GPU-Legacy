function test_greenhouse_gpu64_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

R = load(fullfile(refRoot, ...
    'numerical_candidate17','numerical_results.mat'));

h = R.selectedStep;

assert(isfinite(h) && h>0);

P = repmat(F.p.',3,1);

% Verification cases only
P(2,4) = P(2,4)*0.99;
P(2,10) = P(2,10)*1.01;

P(3,4) = P(3,4)*1.01;
P(3,10) = P(3,10)*0.99;

cases = {
    'Train',F.Ue,F.x0,F.TsTrain;
    'Validation',F.Uv,F.x0v,F.TsValidation
};

tolGPU = 1e-9;
tolSolver = R.tolState;

rows = {};
trajectories = cell(2,1);

for c = 1:2

    caseName = cases{c,1};

    U = cases{c,2};
    x0 = cases{c,3};
    Ts = cases{c,4};

    n = size(U,1);

    fprintf('\n========== %s ==========\n',caseName);

    fprintf('Historical rows: %d\n',n);
    fprintf('Parameter sets: %d\n',size(P,1));
    fprintf('RK4 step: %.6f s\n',h);

    Xcpu = zeros(n*3,9);
    Ycpu = zeros(n*3,6);

    Xadaptive = zeros(n*3,9);
    Yadaptive = zeros(n*3,6);

    timer = tic;

    for r = 1:3

        idx = (r-1)*n+(1:n);

        [Xcpu(idx,:),Ycpu(idx,:)] = ...
            cpuHistory(P(r,:).',U,x0,Ts,h,false);

    end

    tCPU = toc(timer);

    for r = 1:3

        idx = (r-1)*n+(1:n);

        [Xadaptive(idx,:),Yadaptive(idx,:)] = ...
            cpuHistory(P(r,:).',U,x0,Ts,h,true);

        errState = max(abs( ...
            Xcpu(idx,:)-Xadaptive(idx,:)),[],'all');

        errOutput = max(abs( ...
            Ycpu(idx,:)-Yadaptive(idx,:)),[],'all');

        fprintf(['Realization %d: RK4-ode15s state error ' ...
            '%.12e K\n'],r,errState);

        fprintf(['Realization %d: RK4-ode15s output error ' ...
            '%.12e K\n'],r,errOutput);

        assert(errState <= tolSolver);
        assert(errOutput <= tolSolver);

    end

    % Compare nominal realization with frozen tight reference

    reference = R.references{c};

    nominalError = max(abs( ...
        Xcpu(1:n,:)-reference.Z(:,1:9)),[],'all');

    fprintf('Nominal frozen-reference error: %.12e K\n', ...
        nominalError);

    assert(nominalError <= tolSolver);

    fprintf('CPU RK4 time: %.6f s\n',tCPU);

    % Each GPU thread computes one trajectory prefix.
    % This verifies every observation time, not just the final state.

    Pexpanded = repelem(P,n,1);

    stopRows = repmat((1:n).',3,1);

    gpuResults = cell(gpuDeviceCount,1);

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        fprintf('\nGPU: %s\n',d.Name);

        % Warm-up and compilation

        [Xgpu,Ygpu] = greenhouse_rk4_gpu64( ...
            Pexpanded,U,x0,Ts,h,stopRows);

        wait(d);

        timer = tic;

        [Xgpu,Ygpu] = greenhouse_rk4_gpu64( ...
            Pexpanded,U,x0,Ts,h,stopRows);

        tGPU = toc(timer);

        errState = max(abs(Xgpu-Xcpu),[],'all');

        errOutput = max(abs(Ygpu-Ycpu),[],'all');

        errAdaptive = max(abs( ...
            Xgpu-Xadaptive),[],'all');

        fprintf('GPU trajectory verification time: %.6f s\n', ...
            tGPU);

        fprintf('CPU-GPU state error: %.12e K\n',errState);

        fprintf('CPU-GPU output error: %.12e K\n',errOutput);

        fprintf('GPU-ode15s state error: %.12e K\n', ...
            errAdaptive);

        assert(errState<=tolGPU);

        assert(errOutput<=tolGPU);

        assert(errAdaptive<=tolSolver);

        fprintf('FULL TRAJECTORY TEST: PASS\n');

        rows(end+1,:) = {
            caseName,d.Name,n,3,h, ...
            tCPU,tGPU,errState,errOutput, ...
            errAdaptive,true};

        gpuResults{k} = struct( ...
            'Name',d.Name,'X',Xgpu,'Y',Ygpu);

        clear Xgpu Ygpu;

    end

    trajectories{c} = struct( ...
        'Case',caseName, ...
        'Input',U, ...
        'InitialState',x0, ...
        'Ts',Ts, ...
        'Xcpu',Xcpu, ...
        'Ycpu',Ycpu, ...
        'Xadaptive',Xadaptive, ...
        'Yadaptive',Yadaptive, ...
        'GPU',{gpuResults});

end

results = cell2table(rows,'VariableNames',{
    'Case','GPU','HistoricalRows','Realizations', ...
    'Step_s','CPU_s','GPU_Verification_s', ...
    'StateError_K','OutputError_K', ...
    'AdaptiveError_K','Passed'});

disp(results);

outDir = fullfile(refRoot,'gpu_candidate17');

if ~isfolder(outDir)
    mkdir(outDir);
end

writetable(results,fullfile(outDir, ...
    'gpu_fp64_trajectory_verification.csv'));

save(fullfile(outDir, ...
    'gpu_fp64_trajectory_verification.mat'), ...
    'results','trajectories','P','h', ...
    'tolGPU','tolSolver','-v7.3');

fprintf('\nALL GREENHOUSE GPU FP64 TESTS PASSED\n');

end


function [X,Y] = cpuHistory(p,U,x0,Ts,h,adaptive)

n = size(U,1);

X = zeros(n,9);
Y = zeros(n,6);

x = x0(:);

nsub = round(Ts/h);

opt = odeset('RelTol',1e-10,'AbsTol',1e-11);

for k = 1:n

    u = U(k,:).';

    t0 = (k-1)*Ts;

    [~,y] = greenhouse_ode_7state_fixed(t0,x,u,p);

    X(k,:) = x.';
    Y(k,:) = y.';

    if k == n
        break;
    end

    rhs = @(t,z) greenhouse_ode_7state_fixed(t,z,u,p);

    if adaptive

        [~,A] = ode15s(rhs,[t0 t0+Ts],x,opt);

        x = A(end,:).';

    else

        for j = 1:nsub

            t = t0+(j-1)*h;

            k1 = rhs(t,x);

            k2 = rhs(t+h/2,x+h*k1/2);

            k3 = rhs(t+h/2,x+h*k2/2);

            k4 = rhs(t+h,x+h*k3);

            x = x+h/6*(k1+2*k2+2*k3+k4);

            assert(all(isfinite(x)));

        end

    end

end

end
