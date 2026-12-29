function greenhouse_temporal_baseline_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

A = load(fullfile(refRoot, ...
    'uq_candidate17','input_audit.mat'));

outDir = fullfile(refRoot,'uq_candidate17');

outFile = fullfile(outDir,'temporal_baseline.mat');

assert(~isfile(outFile), ...
    'Temporal baseline already exists.');

%% Fixed chronological separation

splitTime = 24*3600;

idxCal = find(A.time<splitTime);

idxHoldout = find(A.time>=splitTime);

assert(numel(idxCal)==8640);

assert(numel(idxHoldout)==8640);

assert(idxHoldout(1)==idxCal(end)+1);

fprintf('\n========== TEMPORAL SPLIT ==========\n');

fprintf('Calibration rows: %d\n',numel(idxCal));

fprintf('Holdout rows: %d\n',numel(idxHoldout));

fprintf('Split time: %.6f s\n',splitTime);

fprintf('Holdout observations excluded from fitting.\n');

%% Calibration portion only

U = A.Uraw(idxCal,:);
Yexp = A.Yraw(idxCal,:);

time = A.time(idxCal);

Ts = 10;
h = 10;

p = F.p;
x0 = F.x0;

fprintf('\n========== CORRECTED TIME BASELINE ==========\n');

fprintf('Model: historical candidate 17\n');

fprintf('Sampling interval: %.6f s\n',Ts);

fprintf('RK4 step: %.6f s\n',h);

fprintf('Re-estimation: disabled\n');

%% Adaptive reference

timer = tic;

[Xref,Yref] = simulateHistory( ...
    p,U,x0,Ts,h,true);

tAdaptive = toc(timer);

fprintf('Adaptive reference time: %.6f s\n',tAdaptive);

%% RK4 comparison

timer = tic;

[Xrk,Yrk] = simulateHistory( ...
    p,U,x0,Ts,h,false);

tRK4 = toc(timer);

stateError = max(abs(Xrk-Xref),[],'all');

outputError = max(abs(Yrk-Yref),[],'all');

fprintf('RK4 time: %.6f s\n',tRK4);

fprintf('Maximum RK4 state error: %.12e K\n', ...
    stateError);

fprintf('Maximum RK4 output error: %.12e K\n', ...
    outputError);

solverPassed = ...
    stateError<=0.01 && outputError<=0.01;

fprintf('RK4 numerical acceptance: %d\n',solverPassed);

%% Experimental agreement on calibration portion

fprintf('\n========== BASELINE MODEL ACCURACY ==========\n');

err = Yref-Yexp;

RMSE = sqrt(mean(err.^2,1)).';

MAE = mean(abs(err),1).';

Bias = mean(err,1).';

MaxError = max(abs(err),[],1).';

fit = nan(6,1);

for j = 1:6

    denom = norm(Yexp(:,j)-mean(Yexp(:,j)));

    if denom>0

        fit(j) = 100*(1-norm(err(:,j))/denom);

    end

end

metrics = table( ...
    F.outputNames(:),RMSE,MAE,Bias,MaxError,fit, ...
    'VariableNames',{
    'Output','RMSE_K','MAE_K','Bias_K', ...
    'MaxError_K','Fit_Percent'});

disp(metrics);

fprintf('Mean output RMSE: %.6f K\n',mean(RMSE));

%% Preserve results

save(outFile, ...
    'idxCal','idxHoldout','splitTime', ...
    'time','U','Yexp', ...
    'p','x0','Ts','h', ...
    'Xref','Yref','Xrk','Yrk', ...
    'stateError','outputError','solverPassed', ...
    'metrics','tAdaptive','tRK4', ...
    '-v7.3');

writetable(metrics,fullfile(outDir, ...
    'temporal_baseline_metrics.csv'));

names = {
    'Time_s','Tout','I','Tw', ...
    'Exp_Tin','Exp_Tpcm','Exp_Tg1', ...
    'Exp_Tg2','Exp_Tg3','Exp_Tg4', ...
    'Sim_Tin','Sim_Tpcm','Sim_Tg1', ...
    'Sim_Tg2','Sim_Tg3','Sim_Tg4'};

trajectory = array2table( ...
    [time,U,Yexp,Yref], ...
    'VariableNames',names);

writetable(trajectory,fullfile(outDir, ...
    'temporal_baseline_calibration.csv'));

fprintf('\nTEMPORAL BASELINE COMPLETED\n');

end


function [X,Y] = simulateHistory(p,U,x0,Ts,h,adaptive)

N = size(U,1);

X = zeros(N,9);
Y = zeros(N,6);

x = x0(:);

nsub = round(Ts/h);

assert(abs(nsub*h-Ts)<1e-10);

opt = odeset('RelTol',1e-10,'AbsTol',1e-11);

for i = 1:N

    u = U(i,:).';

    t = (i-1)*Ts;

    [~,y] = greenhouse_ode_7state_fixed(t,x,u,p);

    X(i,:) = x.';
    Y(i,:) = y.';

    if i==N
        break;
    end

    rhs = @(tt,xx) greenhouse_ode_7state_fixed( ...
        tt,xx,u,p);

    if adaptive

        [~,sol] = ode15s(rhs,[t,t+Ts],x,opt);

        x = sol(end,:).';

    else

        for j = 1:nsub

            tt = t+(j-1)*h;

            k1 = rhs(tt,x);

            k2 = rhs(tt+h/2,x+h*k1/2);

            k3 = rhs(tt+h/2,x+h*k2/2);

            k4 = rhs(tt+h,x+h*k3);

            x = x+h/6*(k1+2*k2+2*k3+k4);

        end

    end

    assert(all(isfinite(x)));

    if mod(i,1440)==0

        fprintf('Integrated: %d/%d samples\n',i,N);

    end

end

end
