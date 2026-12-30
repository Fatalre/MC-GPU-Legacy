function greenhouse_pcm_physical_baseline_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

outDir = fullfile(refRoot,'uq_candidate17');

B = load(fullfile(outDir,'temporal_baseline.mat'));
M = load(fullfile(outDir,'pcm_quality_mask.mat'));

outFile = fullfile(outDir,'pcm_physical_baseline.mat');

assert(~isfile(outFile), ...
    'Physical baseline already exists.');

%% Documented PCM properties

massPCM = 1.0;
cpSolid = 2200;
cpLiquid = 2400;
latentHeat = 170000;

Tsolidus = 35;
Tliquidus = 40;

phaseFraction = 0.95;

pOriginal = B.p;

pPhysical = pOriginal;

pPhysical(9) = massPCM*cpSolid;
pPhysical(10) = massPCM*latentHeat;
pPhysical(11) = (Tsolidus+Tliquidus)/2;

pPhysical(12) = ...
    (Tliquidus-Tsolidus)/(2*erfinv(phaseFraction));

fprintf('\n========== PHYSICAL PCM BASELINE ==========\n');

fprintf('PCM mass: %.6f kg\n',massPCM);
fprintf('Sensible capacity: %.6f J/K\n',pPhysical(9));
fprintf('Latent capacity: %.6f J\n',pPhysical(10));
fprintf('Phase center: %.6f C\n',pPhysical(11));
fprintf('Gaussian width: %.6f K\n',pPhysical(12));

fprintf('Original solar PCM coefficient: %.12e\n', ...
    pOriginal(25));

fprintf('Original soil capacity: %.12e J/K\n', ...
    pOriginal(27));

fprintf('Parameter optimization: disabled\n');
fprintf('Day 2 holdout: excluded\n');

%% High-accuracy simulation

timer = tic;

[Xphysical,Yphysical] = simulateAdaptive( ...
    pPhysical,B.U,B.x0,B.Ts);

elapsed = toc(timer);

fprintf('CPU reference time: %.6f s\n',elapsed);

assert(all(isfinite(Xphysical),'all'));
assert(all(isfinite(Yphysical),'all'));

%% Measurement quality masks

Yexp = B.Yexp;

masks = {
    true(size(Yexp,1),1)
    logical(M.validPCM(:))
    Yexp(:,2)>32
    Yexp(:,2)>=35 & Yexp(:,2)<=40
};

maskNames = {
    'All observations'
    'Quality mask'
    'Recorded PCM > 32 C'
    'Recorded PCM 35-40 C'
};

models = {
    B.Yref
    Yphysical
};

modelNames = {
    'Original17'
    'PhysicalPCM'
};

rows = {};

for j = 1:numel(models)

    err = models{j}(:,2)-Yexp(:,2);

    for k = 1:numel(masks)

        idx = masks{k};

        e = err(idx);

        assert(~isempty(e));

        rows(end+1,:) = {
            modelNames{j}, ...
            maskNames{k}, ...
            nnz(idx), ...
            sqrt(mean(e.^2)), ...
            mean(abs(e)), ...
            mean(e), ...
            max(abs(e))
        };

    end

end

metrics = cell2table(rows,'VariableNames',{
    'Model','Mask','Samples', ...
    'RMSE_K','MAE_K','Bias_K','MaxError_K'});

fprintf('\n========== PCM COMPARISON ==========\n');

disp(metrics);

%% Phase capacity verification

width = pPhysical(12);
Tm = pPhysical(11);

Ceff = pPhysical(9) + ...
    pPhysical(10)/(sqrt(pi)*width).* ...
    exp(-((Xphysical(:,7)-Tm)/width).^2);

fprintf('\n========== PHYSICAL DIAGNOSTICS ==========\n');

fprintf('PCM temperature range: %.6f ... %.6f C\n', ...
    min(Xphysical(:,2)),max(Xphysical(:,2)));

fprintf('Soil temperature range: %.6f ... %.6f C\n', ...
    min(Xphysical(:,9)),max(Xphysical(:,9)));

fprintf('Effective PCM capacity range: %.6f ... %.6f J/K\n', ...
    min(Ceff),max(Ceff));

assert(all(Ceff>0));

Qsolar = pPhysical(25).*B.U(:,2);

fprintf('Maximum direct PCM solar input: %.12e W\n', ...
    max(Qsolar));

fprintf('Integrated direct solar input: %.12e J\n', ...
    sum(Qsolar(1:end-1))*B.Ts);

%% Preserve results

save(outFile, ...
    'pOriginal','pPhysical', ...
    'massPCM','cpSolid','cpLiquid','latentHeat', ...
    'Tsolidus','Tliquidus','phaseFraction', ...
    'Xphysical','Yphysical','metrics', ...
    'Ceff','Qsolar','elapsed', ...
    '-v7.3');

writetable(metrics,fullfile(outDir, ...
    'pcm_physical_baseline_metrics.csv'));

fprintf('\nPHYSICAL PCM BASELINE COMPLETED\n');

end


function [X,Y] = simulateAdaptive(p,U,x0,Ts)

N = size(U,1);

X = zeros(N,9);
Y = zeros(N,6);

x = x0(:);

opt = odeset( ...
    'RelTol',1e-10, ...
    'AbsTol',1e-11);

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

end
