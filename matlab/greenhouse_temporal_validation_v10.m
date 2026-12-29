function greenhouse_temporal_validation_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

outDir = fullfile(refRoot,'uq_candidate17');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

A = load(fullfile(outDir,'input_audit.mat'));
B = load(fullfile(outDir,'temporal_baseline.mat'));
R = load(fullfile(outDir,'refit_physical.mat'));
M = load(fullfile(outDir,'pcm_quality_mask.mat'));

outFile = fullfile(outDir,'temporal_validation.mat');

assert(~isfile(outFile), ...
    'Temporal validation already exists.');

%% Fixed data

U = A.Uraw;
Yexp = A.Yraw;
time = A.time(:);

Ts = 10;

N = size(U,1);

assert(N==17280);

assert(all(abs(diff(time)-Ts)<1e-9));

idxCal = B.idxCal(:);
idxHoldout = B.idxHoldout(:);

assert(numel(idxCal)==8640);
assert(numel(idxHoldout)==8640);

assert(isequal(U(idxCal,:),B.U));
assert(isequal(Yexp(idxCal,:),B.Yexp));

%% Apply the previously defined PCM quality rule

plateau = abs(Yexp(:,2)-30.30)<=1e-9;

edges = diff([false;plateau;false]);

starts = find(edges==1);
ends = find(edges==-1)-1;

invalidPCM = false(N,1);

for k = 1:numel(starts)

    duration = (ends(k)-starts(k))*Ts;

    if duration>=600

        invalidPCM(starts(k):ends(k)) = true;

    end

end

validPCM = ~invalidPCM;

assert(isequal(validPCM(idxCal), ...
    logical(M.validPCM(:))), ...
    'Calibration quality mask changed.');

fprintf('\n========== TEMPORAL VALIDATION ==========\n');

fprintf('Total observations: %d\n',N);
fprintf('Calibration observations: %d\n',numel(idxCal));
fprintf('Holdout observations: %d\n',numel(idxHoldout));

fprintf('Holdout valid PCM: %d\n', ...
    nnz(validPCM(idxHoldout)));

fprintf('Holdout flagged PCM: %d\n', ...
    nnz(invalidPCM(idxHoldout)));

fprintf('Parameter optimization: disabled\n');
fprintf('Day 2 state reset: disabled\n');

%% Frozen candidate parameters

pOriginal = B.p;
pPhysical = R.pFit;
x0 = B.x0;

models = {pOriginal,pPhysical};

modelNames = {
    'Original17'
    'PhysicalJointRefit'
};

periods = {idxCal,idxHoldout};

periodNames = {
    'Day1_Calibration'
    'Day2_TemporalHoldout'
};

Xall = cell(2,1);
Yall = cell(2,1);

rows = {};

%% Continuous simulations

for m = 1:2

    fprintf('\n========== %s ==========\n',modelNames{m});

    timer = tic;

    [X,Y] = simulateAdaptive( ...
        models{m},U,x0,Ts);

    fprintf('Simulation time: %.6f s\n',toc(timer));

    Xall{m} = X;
    Yall{m} = Y;

    if m==1

        repeatErr = max( ...
            abs(Y(idxCal,:)-B.Yref),[],'all');

    else

        repeatErr = max( ...
            abs(Y(idxCal,:)-R.Yfit),[],'all');

    end

    fprintf('Day 1 reproduction error: %.12e K\n', ...
        repeatErr);

    assert(repeatErr<1e-8);

    for k = 1:2

        ids = periods{k};

        for j = 1:6

            use = ids;

            if j==2
                use = ids(validPCM(ids));
            end

            e = Y(use,j)-Yexp(use,j);

            denom = norm( ...
                Yexp(use,j)-mean(Yexp(use,j)));

            fit = NaN;

            if denom>0
                fit = 100*(1-norm(e)/denom);
            end

            rows(end+1,:) = {
                modelNames{m}, ...
                periodNames{k}, ...
                char(F.outputNames(j)), ...
                nnz(use), ...
                sqrt(mean(e.^2)), ...
                mean(abs(e)), ...
                mean(e), ...
                max(abs(e)),fit
            };

        end

    end

end

metrics = cell2table(rows,'VariableNames',{
    'Model','Period','Output','Samples', ...
    'RMSE_K','MAE_K','Bias_K', ...
    'MaxError_K','Fit_Percent'});

disp(metrics);

%% Additional PCM quality scenarios on Day 2

idx = idxHoldout;

pcmMasks = {
    true(numel(idx),1)
    validPCM(idx)
    Yexp(idx,2)>32
    Yexp(idx,2)>=35 & Yexp(idx,2)<=40
};

maskNames = {
    'All'
    'QualityMask'
    'Above32C'
    'Phase35to40C'
};

rows = {};

for m = 1:2

    e = Yall{m}(idx,2)-Yexp(idx,2);

    for k = 1:numel(pcmMasks)

        mask = pcmMasks{k};

        err = e(mask);

        rows(end+1,:) = {
            modelNames{m}, ...
            maskNames{k}, ...
            nnz(mask), ...
            sqrt(mean(err.^2)), ...
            mean(abs(err)), ...
            mean(err)
        };

    end

end

pcmMetrics = cell2table(rows,'VariableNames',{
    'Model','Mask','Samples', ...
    'RMSE_K','MAE_K','Bias_K'});

fprintf('\n========== DAY 2 PCM DIAGNOSTICS ==========\n');

disp(pcmMetrics);

%% Calibration-holdout comparison

rows = {};

for m = 1:2

    for j = 1:6

        id1 = strcmp(metrics.Model,modelNames{m}) & ...
              strcmp(metrics.Period,periodNames{1}) & ...
              strcmp(metrics.Output,char(F.outputNames(j)));

        id2 = strcmp(metrics.Model,modelNames{m}) & ...
              strcmp(metrics.Period,periodNames{2}) & ...
              strcmp(metrics.Output,char(F.outputNames(j)));

        a = metrics.RMSE_K(id1);
        b = metrics.RMSE_K(id2);

        rows(end+1,:) = {
            modelNames{m}, ...
            char(F.outputNames(j)), ...
            a,b,b-a,b/a
        };

    end

end

generalization = cell2table(rows,'VariableNames',{
    'Model','Output','Day1_RMSE_K', ...
    'Day2_RMSE_K','Difference_K','Ratio'});

fprintf('\n========== TEMPORAL GENERALIZATION ==========\n');

disp(generalization);

%% Preserve complete results

save(outFile, ...
    'time','U','Yexp','x0', ...
    'pOriginal','pPhysical', ...
    'idxCal','idxHoldout','validPCM','invalidPCM', ...
    'Xall','Yall','models','modelNames', ...
    'metrics','pcmMetrics','generalization', ...
    '-v7.3');

writetable(metrics,fullfile(outDir, ...
    'temporal_validation_metrics.csv'));

writetable(pcmMetrics,fullfile(outDir, ...
    'temporal_validation_pcm.csv'));

writetable(generalization,fullfile(outDir, ...
    'temporal_generalization.csv'));

fprintf('\nTEMPORAL VALIDATION COMPLETED\n');

fprintf(['Independent experimental validation: ' ...
    'NOT ESTABLISHED\n']);

end


function [X,Y] = simulateAdaptive(p,U,x0,Ts)

N = size(U,1);

X = zeros(N,9);
Y = zeros(N,6);

x = x0(:);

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

    rhs = @(tt,xx) ...
        greenhouse_ode_7state_fixed(tt,xx,u,p);

    [~,sol] = ode15s(rhs,[t,t+Ts],x,opt);

    x = sol(end,:).';

end

assert(all(isfinite(X),'all'));
assert(all(isfinite(Y),'all'));

end
