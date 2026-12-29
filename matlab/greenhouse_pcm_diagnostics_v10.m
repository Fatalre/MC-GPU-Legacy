function greenhouse_pcm_diagnostics_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

B = load(fullfile(refRoot, ...
    'uq_candidate17','temporal_baseline.mat'));

R = load(fullfile(refRoot, ...
    'uq_candidate17','refit_reduced.mat'));

U = B.U;
Yexp = B.Yexp;
time = B.time;

models = {
    'Original17',R.p0,R.Ybefore
    'ReducedRefit',R.pFit,R.Yafter
};

outDir = fullfile(refRoot,'uq_candidate17');

rows = {};

for m = 1:2

    name = models{m,1};
    p = models{m,2};
    Ysaved = models{m,3};

    fprintf('\n========== %s ==========\n',name);

    [X,Y] = simulateAdaptive(p,U,B.x0,B.Ts);

    reproducibility = max(abs(Y-Ysaved),[],'all');

    fprintf('Simulation reproducibility error: %.12e K\n', ...
        reproducibility);

    assert(reproducibility<=1e-8);

    Qair = p(4).*(X(:,1)-X(:,2));

    Qfloor = p(30).*(X(:,9)-X(:,2));

    Qlight = p(25).*U(:,2);

    Qtotal = Qair+Qfloor+Qlight;

    Ceff = p(9)+p(10)/(sqrt(pi)*p(12))* ...
        exp(-((X(:,7)-p(11))/p(12)).^2);

    residual = Y(:,2)-Yexp(:,2);

    quantities = [
        X(:,1),X(:,2),X(:,7),X(:,9), ...
        Yexp(:,2),Qair,Qfloor,Qlight,Qtotal,Ceff
    ];

    labels = {
        'Tin_C','Tpcm_C','TpcmSensor_C', ...
        'Tfloor_C','PCM_measured_C', ...
        'Qair_W','Qfloor_W','Qlight_W', ...
        'Qtotal_W','Ceff_J_K'
    };

    ranges = table( ...
        labels.', ...
        min(quantities,[],1).', ...
        max(quantities,[],1).', ...
        mean(quantities,1).', ...
        'VariableNames',{
        'Quantity','Minimum','Maximum','Mean'});

    disp(ranges);

    %% Illumination regimes

    illuminated = U(:,2)>0.002;

    regimes = {
        'Illuminated',illuminated
        'LowLight',~illuminated
    };

    for r = 1:2

        idx = regimes{r,2};

        e = residual(idx);

        rows(end+1,:) = {
            name,regimes{r,1},nnz(idx), ...
            sqrt(mean(e.^2)),mean(abs(e)),mean(e)};

    end

    %% Hourly temperature and heat flux statistics

    H = floor(time/3600);

    hourly = zeros(24,11);

    for h = 0:23

        idx = H==h;

        hourly(h+1,:) = [
            h
            mean(Yexp(idx,2))
            mean(Y(idx,2))
            mean(X(idx,1))
            mean(X(idx,9))
            mean(U(idx,3))
            mean(Qair(idx))
            mean(Qfloor(idx))
            mean(Qlight(idx))
            mean(Qtotal(idx))
            mean(residual(idx))
        ].';

    end

    hourlyTable = array2table(hourly, ...
        'VariableNames',{
        'Hour','PCM_Exp_C','PCM_Sim_C', ...
        'Tin_Sim_C','Tfloor_Sim_C','Tw_Exp_C', ...
        'Qair_W','Qfloor_W','Qlight_W', ...
        'Qtotal_W','PCM_Bias_K'});

    fprintf('\n========== HOURLY DIAGNOSTICS ==========\n');

    disp(hourlyTable);

    writetable(ranges,fullfile(outDir, ...
        ['pcm_ranges_' name '.csv']));

    writetable(hourlyTable,fullfile(outDir, ...
        ['pcm_hourly_' name '.csv']));

    save(fullfile(outDir, ...
        ['pcm_diagnostics_' name '.mat']), ...
        'X','Y','Yexp','time','p', ...
        'Qair','Qfloor','Qlight','Qtotal', ...
        'Ceff','residual','hourlyTable');

end

summary = cell2table(rows,'VariableNames',{
    'Model','Regime','Samples','RMSE_K','MAE_K','Bias_K'});

fprintf('\n========== PCM REGIME SUMMARY ==========\n');

disp(summary);

writetable(summary,fullfile(outDir, ...
    'pcm_regime_summary.csv'));

fprintf('\nPCM DIAGNOSTICS COMPLETED\n');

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
