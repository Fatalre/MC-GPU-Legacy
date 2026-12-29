function test_greenhouse_admissibility_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

R = load(fullfile(refRoot, ...
    'numerical_candidate17','numerical_results.mat'));

p = F.p;
h = R.selectedStep;

assert(isfinite(h) && h > 0);

tol = R.tolState;

fprintf('\n========== PHYSICAL ADMISSIBILITY ==========\n');

%% Parameter admissibility

assert(all(isfinite(p)));

assert(all(p([1 9 12 13:16 23 26 27]) > 0));

assert(all(p([2:8 10 17:22 25 28:31]) >= 0));

assert(p(24) >= 0 && p(24) <= 1);

fprintf('Parameter admissibility: PASS\n');

%% Thermal equilibrium

xEq = 20*ones(9,1);
uEq = [20;0;20];

dx = greenhouse_ode_7state_fixed(0,xEq,uEq,p);

eqError = max(abs(dx));

fprintf('Equilibrium derivative: %.12e K/s\n',eqError);

assert(eqError < 1e-12);

fprintf('Thermal equilibrium: PASS\n');

%% Controlled heating and cooling

x0 = 25*ones(9,1);

duration = 7200;

U = [45 0 45;25 0 25];

t = (0:h:duration).';

assert(abs(t(end)-duration) < 1e-10);

Xrk = [];
Xref = [];

xr = x0;
xa = x0;

opt = odeset( ...
    'RelTol',1e-10, ...
    'AbsTol',1e-11);

phaseNames = {'Heating','Cooling'};

rows = {};

for phase = 1:2

    u = U(phase,:).';

    rhs = @(t,x) ...
        greenhouse_ode_7state_fixed(t,x,u,p);

    [~,A] = ode15s(rhs,t,xa,opt);

    B = zeros(numel(t),9);

    B(1,:) = xr.';

    for j = 1:numel(t)-1

        k1 = rhs(t(j),xr);

        k2 = rhs(t(j)+h/2,xr+h*k1/2);

        k3 = rhs(t(j)+h/2,xr+h*k2/2);

        k4 = rhs(t(j)+h,xr+h*k3);

        xr = xr+h/6*(k1+2*k2+2*k3+k4);

        assert(all(isfinite(xr)));

        B(j+1,:) = xr.';

    end

    xa = A(end,:).';

    err = max(abs(A-B),[],'all');

    minT = min(B,[],'all');
    maxT = max(B,[],'all');

    pcmMin = min(B(:,2));
    pcmMax = max(B(:,2));

    Ceff = p(9)+p(10)/(sqrt(pi)*p(12))* ...
        exp(-((B(:,7)-p(11))/p(12)).^2);

    fprintf('\n========== %s ==========\n', ...
        phaseNames{phase});

    fprintf('RK4 step: %.6f s\n',h);

    fprintf('Maximum trajectory error: %.12e K\n',err);

    fprintf('Temperature range: %.6f ... %.6f C\n', ...
        minT,maxT);

    fprintf('PCM range: %.6f ... %.6f C\n', ...
        pcmMin,pcmMax);

    fprintf('Effective PCM capacity: %.6f ... %.6f J/K\n', ...
        min(Ceff),max(Ceff));

    assert(err <= tol,'Trajectory accuracy failed.');

    assert(minT >= 20-tol);

    assert(maxT <= 45+tol);

    assert(all(isfinite(Ceff) & Ceff > 0));

    if phase == 1

        assert(B(1,7) < p(11)-p(12));
        assert(B(end,7) > p(11)+p(12));

    else

        assert(B(1,7) > p(11)+p(12));
        assert(B(end,7) < p(11)-p(12));

    end

    fprintf('Phase-transition traversal: PASS\n');

    rows(end+1,:) = { ...
        phaseNames{phase},h,err,minT,maxT, ...
        pcmMin,pcmMax,min(Ceff),max(Ceff),true};

    if phase == 1

        Xrk = B;
        Xref = A;

    else

        Xrk = [Xrk;B(2:end,:)];
        Xref = [Xref;A(2:end,:)];

    end

end

results = cell2table(rows,'VariableNames',{ ...
    'Phase','Step_s','TrajectoryError_K', ...
    'MinTemperature_C','MaxTemperature_C', ...
    'PCM_Min_C','PCM_Max_C', ...
    'MinCapacity_J_K','MaxCapacity_J_K','Passed'});

disp(results);

time_s = (0:h:2*duration).';

outDir = fullfile(refRoot,'numerical_candidate17');

writetable(results,fullfile(outDir, ...
    'physical_admissibility.csv'));

save(fullfile(outDir,'physical_admissibility.mat'), ...
    'results','Xrk','Xref','time_s','p','h','tol','U','x0');

fprintf('\nALL PHYSICAL ADMISSIBILITY TESTS PASSED\n');

end
