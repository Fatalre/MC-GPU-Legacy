function greenhouse_refit_reduced_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

B = load(fullfile(refRoot, ...
    'uq_candidate17','temporal_baseline.mat'));

outDir = fullfile(refRoot,'uq_candidate17');

outFile = fullfile(outDir,'refit_reduced.mat');

assert(~isfile(outFile), ...
    'Reduced refit already exists.');

p0 = B.p;

U = B.U;
Yexp = B.Yexp;

x0 = B.x0;
Ts = B.Ts;

params = F.params;

%% Reduced parameterization

groups = {
    1
    2
    4
    9
    10
    12
    29
    30
    26
    17:20
    5:8
};

names = {
    'Cin'
    'UA'
    'hip'
    'Cpcm_m'
    'L_eff'
    'dT'
    'haf'
    'hfp'
    'tau_w'
    'hwScale'
    'higScale'
};

M = numel(groups);

lb = zeros(M,1);
ub = zeros(M,1);

for k = 1:M

    ids = groups{k};

    assert(all(p0(ids)>0));

    factorMin = max([
        0.1
        params.Lower(ids)./p0(ids)
    ]);

    factorMax = min([
        10
        params.Upper(ids)./p0(ids)
    ]);

    assert(factorMin<=1 && factorMax>=1);

    lb(k) = log(factorMin);

    ub(k) = log(factorMax);

end

q0 = zeros(M,1);

sigma = std(Yexp,0,1);

sigma(sigma==0) = 1;

fprintf('\n========== REDUCED MODEL FIT ==========\n');

fprintf('Calibration samples: %d\n',size(U,1));

fprintf('Original free parameters: %d\n',nnz(~params.Fixed));

fprintf('Reduced optimization variables: %d\n',M);

fprintf('Initial conditions: fixed\n');

fprintf('Holdout data: excluded\n');

bounds = table(names,exp(lb),exp(ub), ...
    'VariableNames',{
    'Variable','MinMultiplier','MaxMultiplier'});

disp(bounds);

%% Baseline

Ybefore = simulateAdaptive( ...
    p0,U,x0,Ts,1e-10);

rBefore = weightedResidual(Ybefore,Yexp,sigma);

costBefore = sum(rBefore.^2);

fprintf('Initial weighted objective: %.12e\n',costBefore);

%% Optimization

options = optimoptions('lsqnonlin', ...
    'Display','iter', ...
    'MaxIterations',30, ...
    'MaxFunctionEvaluations',450, ...
    'FiniteDifferenceType','forward', ...
    'FiniteDifferenceStepSize',1e-3, ...
    'FunctionTolerance',1e-7, ...
    'StepTolerance',1e-6, ...
    'OptimalityTolerance',1e-6, ...
    'UseParallel',false);

objective = @(q) residual( ...
    q,p0,groups,U,Yexp,x0,Ts,sigma);

optimizerFile = fullfile(outDir, ...
    'refit_reduced_optimizer_checkpoint.mat');

if isfile(optimizerFile)

    C = load(optimizerFile);

    assert(isequal(C.p0,p0));
    assert(isequal(C.groups,groups));
    assert(isequal(C.lb,lb));
    assert(isequal(C.ub,ub));
    assert(isequal(C.U,U));
    assert(isequal(C.Yexp,Yexp));
    assert(isequal(C.x0,x0));
    assert(isequal(C.Ts,Ts));
    assert(isequal(C.sigma,sigma));

    q = C.q;
    resnorm = C.resnorm;
    exitflag = C.exitflag;
    output = C.output;
    J = C.J;
    fitSeconds = C.fitSeconds;

    fprintf('Optimizer result restored from checkpoint.\\n');

else

    timer = tic;

    [q,resnorm,~,exitflag,output,~,J] = ...
        lsqnonlin(objective,q0,lb,ub,options);

    fitSeconds = toc(timer);

    save(optimizerFile, ...
        'q','resnorm','exitflag','output','J', ...
        'fitSeconds','p0','groups','lb','ub', ...
        'U','Yexp','x0','Ts','sigma','-v7.3');

    fprintf('Optimizer checkpoint saved.\\n');

end

%% High-accuracy reevaluation

pFit = expandParameters(q,p0,groups);

Yafter = simulateAdaptive( ...
    pFit,U,x0,Ts,1e-10);

rAfter = weightedResidual(Yafter,Yexp,sigma);

costAfter = sum(rAfter.^2);

fprintf('\n========== OPTIMIZATION RESULTS ==========\n');

fprintf('Elapsed time: %.6f s\n',fitSeconds);

fprintf('Exit flag: %d\n',exitflag);

fprintf('Initial objective: %.12e\n',costBefore);

fprintf('Final objective: %.12e\n',costAfter);

fprintf('Objective reduction: %.6f %%\n', ...
    100*(1-costAfter/costBefore));

disp(output);

%% Parameter comparison

multiplier = pFit./p0;

modified = abs(pFit-p0)>0;

parameterResults = table( ...
    params.Name,p0,pFit,multiplier,modified, ...
    'VariableNames',{
    'Parameter','Original','Reidentified', ...
    'Multiplier','Modified'});

disp(parameterResults);

groupResults = table( ...
    names,exp(q),exp(lb),exp(ub), ...
    'VariableNames',{
    'Variable','Multiplier','Lower','Upper'});

disp(groupResults);

%% Experimental metrics

errBefore = Ybefore-Yexp;

errAfter = Yafter-Yexp;

RMSEbefore = sqrt(mean(errBefore.^2,1)).';

RMSEafter = sqrt(mean(errAfter.^2,1)).';

MAEbefore = mean(abs(errBefore),1).';

MAEafter = mean(abs(errAfter),1).';

BiasBefore = mean(errBefore,1).';

BiasAfter = mean(errAfter,1).';

improvement = 100*(1-RMSEafter./RMSEbefore);

metrics = table(F.outputNames(:), ...
    RMSEbefore,RMSEafter, ...
    MAEbefore,MAEafter, ...
    BiasBefore,BiasAfter,improvement, ...
    'VariableNames',{
    'Output','RMSE_Before_K','RMSE_After_K', ...
    'MAE_Before_K','MAE_After_K', ...
    'Bias_Before_K','Bias_After_K','Improvement_Percent'});

fprintf('\n========== CALIBRATION METRICS ==========\n');

disp(metrics);

fprintf('Mean RMSE before: %.6f K\n',mean(RMSEbefore));

fprintf('Mean RMSE after: %.6f K\n',mean(RMSEafter));

%% Reduced Jacobian diagnostics

singularValues = svd(full(J),'econ');

fprintf('\n========== REDUCED JACOBIAN ==========\n');

disp(singularValues);

fprintf('Condition number: %.12e\n', ...
    singularValues(1)/singularValues(end));

activeBounds = ...
    abs(q-lb)<1e-5 | abs(q-ub)<1e-5;

fprintf('Variables at bounds: %d\n',nnz(activeBounds));

disp(names(activeBounds));

%% Preserve candidate without altering frozen model

save(outFile, ...
    'p0','pFit','x0','Ts','q','lb','ub', ...
    'groups','names','J','singularValues', ...
    'sigma','exitflag','output','resnorm', ...
    'costBefore','costAfter','fitSeconds', ...
    'parameterResults','groupResults','metrics', ...
    'activeBounds','Ybefore','Yafter','Yexp', ...
    '-v7.3');

writetable(parameterResults,fullfile(outDir, ...
    'refit_reduced_parameters.csv'));

writetable(groupResults,fullfile(outDir, ...
    'refit_reduced_groups.csv'));

writetable(metrics,fullfile(outDir, ...
    'refit_reduced_metrics.csv'));

assert(costAfter<=costBefore);

if exitflag<=0

    fprintf('\nWARNING: Optimizer convergence not confirmed.\n');

end

fprintf('\nREDUCED REFIT COMPLETED\n');

end


function p = expandParameters(q,p0,groups)

p = p0;

for k = 1:numel(groups)

    ids = groups{k};

    p(ids) = p0(ids).*exp(q(k));

end

end


function r = residual( ...
    q,p0,groups,U,Yexp,x0,Ts,sigma)

p = expandParameters(q,p0,groups);

Y = simulateAdaptive(p,U,x0,Ts,1e-8);

r = weightedResidual(Y,Yexp,sigma);

end


function r = weightedResidual(Y,Yexp,sigma)

R = (Y-Yexp)./sigma/sqrt(size(Yexp,1));

r = R(:);

end


function Y = simulateAdaptive(p,U,x0,Ts,rtol)

N = size(U,1);

Y = zeros(N,6);

x = x0(:);

opt = odeset( ...
    'RelTol',rtol, ...
    'AbsTol',rtol/10);

for i = 1:N

    u = U(i,:).';

    t = (i-1)*Ts;

    [~,y] = greenhouse_ode_7state_fixed(t,x,u,p);

    Y(i,:) = y.';

    if i==N
        break;
    end

    rhs = @(tt,xx) ...
        greenhouse_ode_7state_fixed(tt,xx,u,p);

    [~,sol] = ode15s(rhs,[t,t+Ts],x,opt);

    x = sol(end,:).';

end

assert(all(isfinite(Y),'all'));

end
