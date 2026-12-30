function greenhouse_solar_identification_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

outDir = fullfile(refRoot,'uq_candidate17');

B = load(fullfile(outDir,'temporal_baseline.mat'));
M = load(fullfile(outDir,'pcm_quality_mask.mat'));
P = load(fullfile(outDir,'pcm_physical_baseline.mat'));

outFile = fullfile(outDir,'solar_identification.mat');

assert(~isfile(outFile), ...
    'Solar identification already exists.');

%% Geometry and physical assumptions

mass = 1;
rho = 820;

Do = 0.020;
wall = 0.002;
Di = Do-2*wall;

volume = mass/rho;
tubeLength = volume/(pi*Di^2/4);

projectedArea = Do*tubeLength;

luminousEfficacy = 120;
lightNormalization = 100000;

kMax = projectedArea* ...
    lightNormalization/luminousEfficacy;

p0 = P.pPhysical;

valid = logical(M.validPCM(:));

assert(nnz(valid)==5708);

fprintf('\n========== SOLAR IDENTIFICATION ==========\n');

fprintf('Tube length: %.6f m\n',tubeLength);
fprintf('Projected area: %.6f m2\n',projectedArea);

fprintf('Solar coefficient lower bound: 0 W\n');
fprintf('Solar coefficient upper bound: %.6f W\n',kMax);

fprintf('Original coefficient: %.12e W\n',p0(25));

fprintf('Calibration observations: %d\n',nnz(valid));
fprintf('Holdout data: excluded\n');

%% Preliminary parameter sweep

grid = linspace(0,kMax,11).';

cost = zeros(size(grid));

timer = tic;

for k = 1:numel(grid)

    cost(k) = objective( ...
        grid(k),p0,B,valid);

    fprintf('Solar coefficient: %10.4f | RMSE: %.6f K\n', ...
        grid(k),sqrt(cost(k)));

end

[~,idx] = min(cost);

lo = grid(max(1,idx-1));
hi = grid(min(numel(grid),idx+1));

%% Local bounded optimization

opt = optimset( ...
    'Display','iter', ...
    'TolX',0.001, ...
    'MaxFunEvals',40);

[kLocal,localCost,exitflag] = fminbnd( ...
    @(k) objective(k,p0,B,valid), ...
    lo,hi,opt);

candidates = [grid;kLocal];
candidateCosts = [cost;localCost];

[~,best] = min(candidateCosts);

kFit = candidates(best);

pFit = p0;
pFit(25) = kFit;

[Xfit,Yfit] = simulateAdaptive( ...
    pFit,B.U,B.x0,B.Ts,1e-10);

fitSeconds = toc(timer);

%% Metrics for all six outputs

Yexp = B.Yexp;

masks = true(size(Yexp));
masks(:,2) = valid;

rows = {};

for j = 1:6

    idx = masks(:,j);

    e0 = P.Yphysical(idx,j)-Yexp(idx,j);
    e1 = Yfit(idx,j)-Yexp(idx,j);

    rows(end+1,:) = {
        j,nnz(idx), ...
        sqrt(mean(e0.^2)), ...
        sqrt(mean(e1.^2)), ...
        mean(e0),mean(e1)
    };

end

metrics = cell2table(rows,'VariableNames',{
    'Output','Samples', ...
    'RMSE_Before_K','RMSE_After_K', ...
    'Bias_Before_K','Bias_After_K'});

fprintf('\n========== SOLAR FIT RESULTS ==========\n');

fprintf('Selected coefficient: %.6f W\n',kFit);
fprintf('Upper-bound fraction: %.6f %%\n',100*kFit/kMax);
fprintf('Optimization exit flag: %d\n',exitflag);
fprintf('Elapsed time: %.6f s\n',fitSeconds);

Qsolar = kFit.*B.U(:,2);

Esolar = sum(Qsolar(1:end-1))*B.Ts;

fprintf('Maximum PCM solar power: %.6f W\n',max(Qsolar));
fprintf('Integrated solar energy: %.6f kJ\n',Esolar/1000);

fprintf('PCM range: %.6f ... %.6f C\n', ...
    min(Xfit(:,2)),max(Xfit(:,2)));

fprintf('Soil range: %.6f ... %.6f C\n', ...
    min(Xfit(:,9)),max(Xfit(:,9)));

disp(metrics);

atUpperBound = kFit>=0.999*kMax;

fprintf('Upper bound active: %d\n',atUpperBound);

if atUpperBound

    fprintf(['WARNING: Optimal solar coefficient ' ...
        'reached the imposed scenario bound.\n']);

end

%% Additional PCM diagnostics

mask32 = B.Yexp(:,2)>32;

maskPhase = B.Yexp(:,2)>=35 & ...
    B.Yexp(:,2)<=40;

e = Yfit(:,2)-B.Yexp(:,2);

fprintf('PCM RMSE above 32 C: %.6f K\n', ...
    sqrt(mean(e(mask32).^2)));

fprintf('PCM RMSE in 35-40 C: %.6f K\n', ...
    sqrt(mean(e(maskPhase).^2)));

%% Save candidate and diagnostics

sweep = table(grid,sqrt(cost), ...
    'VariableNames',{'SolarCoefficient_W','RMSE_K'});

save(outFile, ...
    'p0','pFit','kFit','kMax', ...
    'mass','rho','Do','Di','wall', ...
    'tubeLength','projectedArea', ...
    'luminousEfficacy','lightNormalization', ...
    'grid','cost','sweep','metrics', ...
    'Xfit','Yfit','Qsolar','Esolar', ...
    'exitflag','atUpperBound','fitSeconds', ...
    '-v7.3');

writetable(sweep,fullfile(outDir, ...
    'solar_identification_sweep.csv'));

writetable(metrics,fullfile(outDir, ...
    'solar_identification_metrics.csv'));

fprintf('\nSOLAR IDENTIFICATION COMPLETED\n');

end


function cost = objective(k,p,B,valid)

p(25) = k;

[~,Y] = simulateAdaptive( ...
    p,B.U,B.x0,B.Ts,1e-8);

e = Y(valid,2)-B.Yexp(valid,2);

cost = mean(e.^2);

end


function [X,Y] = simulateAdaptive(p,U,x0,Ts,rtol)

N = size(U,1);

X = zeros(N,9);
Y = zeros(N,6);

x = x0(:);

opt = odeset( ...
    'RelTol',rtol, ...
    'AbsTol',rtol/10);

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
