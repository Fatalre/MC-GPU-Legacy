function greenhouse_refit_physical_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

outDir = fullfile(refRoot,'uq_candidate17');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

B = load(fullfile(outDir,'temporal_baseline.mat'));
M = load(fullfile(outDir,'pcm_quality_mask.mat'));
P = load(fullfile(outDir,'pcm_physical_baseline.mat'));
S = load(fullfile(outDir,'solar_identification.mat'));
R = load(fullfile(outDir,'refit_reduced.mat'));

outFile = fullfile(outDir,'refit_physical.mat');

checkpoint = fullfile(outDir, ...
    'refit_physical_optimizer.mat');

assert(~isfile(outFile), ...
    'Physical refit already exists.');

p0 = S.pFit;

U = B.U;
Yexp = B.Yexp;
Ts = B.Ts;
x0 = B.x0;

kMax = S.kMax;

valid = true(size(Yexp));
valid(:,2) = logical(M.validPCM(:));

counts = sum(valid,1);

assert(counts(2)==5708);

%% Reduced parameterization

groups = {
    1
    2
    4
    29
    30
    26
    17:20
    5:8
    27
    28
};

names = {
    'Cin'
    'UA'
    'hip'
    'haf'
    'hfp'
    'tau_w'
    'hwScale'
    'higScale'
    'Cfloor'
    'UAf'
    'kI_pcm'
};

n = numel(groups);

lb = zeros(n+1,1);
ub = zeros(n+1,1);

for k = 1:n

    ids = groups{k};

    assert(all(p0(ids)>0));

    if isequal(ids,27)

        minFactor = F.params.Lower(ids)/p0(ids);
        maxFactor = F.params.Upper(ids)/p0(ids);

    else

        minFactor = max([
            0.1
            F.params.Lower(ids)./p0(ids)
        ]);

        maxFactor = min([
            10
            F.params.Upper(ids)./p0(ids)
        ]);

    end

    assert(minFactor>0);
    assert(minFactor<=1);
    assert(maxFactor>=1);

    lb(k) = log(minFactor);
    ub(k) = log(maxFactor);

end

% Solar coefficient is linear, not logarithmic

lb(end) = 0;
ub(end) = 1;

q0 = zeros(n+1,1);
q0(end) = p0(25)/kMax;

q0 = max(lb,min(ub,q0));

%% Balanced contributions from three subsystems

% Air: 1/3
% PCM: 1/3
% Four gravel outputs combined: 1/3

weights = [1/3,1/3,repmat(1/12,1,4)];

assert(abs(sum(weights)-1)<1e-12);

fprintf('\n========== PHYSICAL MODEL REFIT ==========\n');

fprintf('Calibration observations: %d\n',size(U,1));
fprintf('PCM observations retained: %d\n',counts(2));
fprintf('Optimization variables: %d\n',numel(q0));

fprintf('Day 2 holdout: excluded\n');
fprintf('PCM thermophysical properties: fixed\n');
fprintf('Initial states: fixed\n');

bounds = table(names,lb,ub,q0, ...
    'VariableNames',{'Parameter','Lower','Upper','Initial'});

disp(bounds);

%% Initial simulation

[Xbefore,Ybefore] = simulateAdaptive( ...
    p0,U,x0,Ts,1e-10);

r0 = weightedResidual( ...
    Ybefore,Yexp,valid,counts,weights);

costBefore = sum(r0.^2);

fprintf('Initial weighted objective: %.12e\n',costBefore);

%% Optimization

objective = @(q) residual( ...
    q,p0,groups,kMax,U,Yexp,x0,Ts, ...
    valid,counts,weights);

options = optimoptions('lsqnonlin', ...
    'Display','iter', ...
    'MaxIterations',40, ...
    'MaxFunctionEvaluations',600, ...
    'FiniteDifferenceType','forward', ...
    'FiniteDifferenceStepSize',1e-3, ...
    'FunctionTolerance',1e-7, ...
    'StepTolerance',1e-6, ...
    'OptimalityTolerance',1e-6, ...
    'UseParallel',false);

if isfile(checkpoint)

    C = load(checkpoint);

    assert(isequal(C.p0,p0));
    assert(isequal(C.lb,lb));
    assert(isequal(C.ub,ub));
    assert(isequal(C.U,U));
    assert(isequal(C.Yexp,Yexp));
    assert(isequal(C.valid,valid));
    assert(isequal(C.x0,x0));
    assert(isequal(C.Ts,Ts));
    assert(isequal(C.weights,weights));
    assert(isequal(C.kMax,kMax));
    assert(isequal(C.groups,groups));

    q = C.q;
    resnorm = C.resnorm;
    exitflag = C.exitflag;
    output = C.output;
    J = C.J;
    fitSeconds = C.fitSeconds;

    fprintf('Optimizer checkpoint recovered.\n');

else

    timer = tic;

    [q,resnorm,~,exitflag,output,~,J] = ...
        lsqnonlin(objective,q0,lb,ub,options);

    fitSeconds = toc(timer);

    save(checkpoint, ...
        'q','resnorm','exitflag','output','J', ...
        'fitSeconds','p0','lb','ub', ...
        'U','Yexp','valid','x0','Ts', ...
        'weights','kMax','groups','-v7.3');

    fprintf('Optimizer checkpoint saved.\n');

end

%% Tight-tolerance final evaluation

pFit = expandParameters(q,p0,groups,kMax);

assert(isequal(pFit(9:12),p0(9:12)));

[Xfit,Yfit] = simulateAdaptive( ...
    pFit,U,x0,Ts,1e-10);

rFit = weightedResidual( ...
    Yfit,Yexp,valid,counts,weights);

costAfter = sum(rFit.^2);

fprintf('\n========== PHYSICAL FIT RESULTS ==========\n');

fprintf('Optimization time: %.6f s\n',fitSeconds);
fprintf('Exit flag: %d\n',exitflag);

fprintf('Initial objective: %.12e\n',costBefore);
fprintf('Final objective: %.12e\n',costAfter);

fprintf('Objective reduction: %.6f %%\n', ...
    100*(1-costAfter/costBefore));

%% Compare all calibration candidates

models = {
    B.Yref
    R.Yafter
    P.Yphysical
    S.Yfit
    Yfit
};

modelNames = {
    'Original17'
    'ReducedRefit'
    'PhysicalPCM'
    'SolarOnly'
    'PhysicalJointRefit'
};

rows = {};

for m = 1:numel(models)

    Y = models{m};

    for j = 1:6

        idx = valid(:,j);

        e = Y(idx,j)-Yexp(idx,j);

        rows(end+1,:) = {
            modelNames{m}, ...
            char(F.outputNames(j)), ...
            nnz(idx), ...
            sqrt(mean(e.^2)), ...
            mean(abs(e)), ...
            mean(e), ...
            max(abs(e))
        };

    end

end

metrics = cell2table(rows,'VariableNames',{
    'Model','Output','Samples', ...
    'RMSE_K','MAE_K','Bias_K','MaxError_K'});

disp(metrics);

%% Parameter diagnostics

parameterResults = table( ...
    F.params.Name, ...
    B.p,p0,pFit, ...
    'VariableNames',{
    'Parameter','Original','InitialPhysical','Fitted'});

disp(parameterResults);

activeBounds = ...
    abs(q-lb)<1e-5 | abs(q-ub)<1e-5;

fprintf('\nActive optimization bounds: %d\n', ...
    nnz(activeBounds));

disp(names(activeBounds));

%% Identifiability diagnostics

singularValues = svd(full(J),'econ');

conditionNumber = ...
    singularValues(1)/singularValues(end);

fprintf('\n========== JACOBIAN DIAGNOSTICS ==========\n');

fprintf('Condition number: %.12e\n',conditionNumber);

fprintf('Relative singular values:\n');

disp(singularValues/singularValues(1));

%% PCM and soil diagnostics

errPCM = Yfit(:,2)-Yexp(:,2);

mask32 = Yexp(:,2)>32;

maskPhase = Yexp(:,2)>=35 & Yexp(:,2)<=40;

fprintf('\n========== PHYSICAL DIAGNOSTICS ==========\n');

fprintf('PCM RMSE above 32 C: %.6f K\n', ...
    sqrt(mean(errPCM(mask32).^2)));

fprintf('PCM RMSE in 35-40 C: %.6f K\n', ...
    sqrt(mean(errPCM(maskPhase).^2)));

fprintf('Solar coefficient: %.6f / %.6f W\n', ...
    pFit(25),kMax);

fprintf('Effective soil heat capacity: %.6e J/K\n', ...
    pFit(27));

fprintf('Soil temperature range: %.6f ... %.6f C\n', ...
    min(Xfit(:,9)),max(Xfit(:,9)));

fprintf('PCM temperature range: %.6f ... %.6f C\n', ...
    min(Xfit(:,2)),max(Xfit(:,2)));

%% Save results

save(outFile, ...
    'p0','pFit','q','lb','ub', ...
    'groups','names','weights','valid','counts', ...
    'x0','Ts','kMax', ...
    'costBefore','costAfter','resnorm', ...
    'exitflag','output','fitSeconds','J', ...
    'singularValues','conditionNumber', ...
    'activeBounds','metrics','parameterResults', ...
    'Xbefore','Ybefore','Xfit','Yfit', ...
    '-v7.3');

writetable(metrics,fullfile(outDir, ...
    'refit_physical_metrics.csv'));

writetable(parameterResults,fullfile(outDir, ...
    'refit_physical_parameters.csv'));

if exitflag<=0
    fprintf('WARNING: convergence not confirmed.\n');
end

fprintf('\nPHYSICAL JOINT REFIT COMPLETED\n');

end


function p = expandParameters(q,p0,groups,kMax)

p = p0;

for k = 1:numel(groups)

    ids = groups{k};

    p(ids) = p0(ids).*exp(q(k));

end

p(25) = q(end)*kMax;

end


function r = residual(q,p0,groups,kMax,U,Yexp, ...
    x0,Ts,valid,counts,weights)

p = expandParameters(q,p0,groups,kMax);

[~,Y] = simulateAdaptive(p,U,x0,Ts,1e-8);

r = weightedResidual( ...
    Y,Yexp,valid,counts,weights);

end


function r = weightedResidual( ...
    Y,Yexp,valid,counts,weights)

E = Y-Yexp;

E = E.*sqrt(weights./counts);

r = E(valid);

assert(all(isfinite(r)));

end


function [X,Y] = simulateAdaptive(p,U,x0,Ts,rtol)

N = size(U,1);

X = zeros(N,9);
Y = zeros(N,6);

x = x0(:);

opt = odeset('RelTol',rtol,'AbsTol',rtol/10);

for i = 1:N

    u = U(i,:).';
    t = (i-1)*Ts;

    [~,y] = greenhouse_ode_7state_fixed(t,x,u,p);

    X(i,:) = x.';
    Y(i,:) = y.';

    if i==N
        break;
    end

    rhs = @(tt,xx) ...
        greenhouse_ode_7state_fixed(tt,xx,u,p);

    [~,sol] = ode15s(rhs,[t,t+Ts],x,opt);

    x = sol(end,:).';

end

assert(all(isfinite(X),'all'));
assert(all(isfinite(Y),'all'));

end
