function greenhouse_numerical_verification_v10(refRoot)

sourceDir = fullfile(refRoot,'matlab');

addpath(sourceDir,'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

B = load(fullfile(refRoot, ...
    'cpu_reference_candidate17','cpu_fp64_reference.mat'));

outDir = fullfile(refRoot,'numerical_candidate17');

if ~isfolder(outDir)
    mkdir(outDir);
end

assert(~isfile(fullfile(outDir,'numerical_results.mat')));

p = F.p;

assert(p(10) > 0);

assert(all(p([1 9 12 13:16 23 26 27]) > 0));

stepSizes = [10 5 2.5 1.25];

% Preliminary numerical tolerance for this benchmark only
tolState = 0.01;
tolReference = 1e-4;

cases = {
    'Train', F.Ue, F.x0, F.TsTrain, B.Ytrain;
    'Validation', F.Uv, F.x0v, F.TsValidation, B.Yvalidation
};

rows = {};
references = cell(2,1);

for c = 1:2

    caseName = cases{c,1};
    U = cases{c,2};
    x0 = cases{c,3};
    Ts = cases{c,4};
    Yhistorical = cases{c,5};

    fprintf('\n========== %s ==========\n',caseName);

    %% Verify adaptive reference convergence

    tic;

    Zcoarse = solveHistory( ...
        p,U,x0,Ts,'ode15s',1e-8,0);

    tCoarse = toc;

    tic;

    Zref = solveHistory( ...
        p,U,x0,Ts,'ode15s',1e-10,0);

    tRef = toc;

    errRef = max(abs( ...
        Zcoarse(:,1:9)-Zref(:,1:9)),[],'all');

    fprintf('Adaptive reference difference: %.12e K\n', ...
        errRef);

    assert(errRef < tolReference, ...
        'Adaptive reference convergence failed.');

    Yref = outputs(Zref,p);

    oldDifference = max(abs( ...
        Yref-Yhistorical),[],'all');

    fprintf('Tight vs historical difference: %.12e K\n', ...
        oldDifference);

    [energyJ,energyRel] = energyBalance(Zref,p);

    fprintf('Reference energy residual: %.12e J\n', ...
        energyJ);

    fprintf('Reference relative residual: %.12e\n', ...
        energyRel);

    assert(energyRel < 1e-8);

    fprintf('PCM temperature range: %.6f ... %.6f C\n', ...
        min(Zref(:,2)),max(Zref(:,2)));

    fprintf('PCM sensor temperature range: %.6f ... %.6f C\n', ...
        min(Zref(:,7)),max(Zref(:,7)));

    extra = p(10)/(sqrt(pi)*p(12)) .* ...
        exp(-((Zref(:,7)-p(11))./p(12)).^2);

    fprintf('Maximum latent capacity contribution: %.6f J/K\n', ...
        max(extra));

    rows(end+1,:) = { ...
        caseName,'ode15s-reference',NaN,tRef, ...
        0,0,energyJ,energyRel,true};

    references{c} = struct( ...
        'Z',Zref,'Y',Yref,'U',U,'Ts',Ts, ...
        'adaptiveError',errRef, ...
        'historicalDifference',oldDifference, ...
        'coarseSeconds',tCoarse);

    %% Fixed-step RK4 convergence

    for h = stepSizes

        fprintf('\nRK4 step: %.4f s\n',h);

        timer = tic;

        try

            Zrk = solveHistory( ...
                p,U,x0,Ts,'rk4',0,h);

            elapsed = toc(timer);

            assert(all(isfinite(Zrk),'all'));

            Yrk = outputs(Zrk,p);

            errState = max(abs( ...
                Zrk(:,1:9)-Zref(:,1:9)),[],'all');

            errOutput = max(abs( ...
                Yrk-Yref),[],'all');

            [energyJ,energyRel] = energyBalance(Zrk,p);

            passed = errState <= tolState && ...
                errOutput <= tolState && ...
                energyRel < 1e-8;

            fprintf('Time: %.6f s\n',elapsed);

            fprintf('Max state error: %.12e K\n',errState);

            fprintf('Max output error: %.12e K\n',errOutput);

            fprintf('Energy residual: %.12e J\n',energyJ);

            fprintf('Relative energy residual: %.12e\n',energyRel);

            fprintf('Numerical test: %d\n',passed);

            rows(end+1,:) = { ...
                caseName,'RK4',h,elapsed, ...
                errState,errOutput, ...
                energyJ,energyRel,passed};

        catch ME

            fprintf('RK4 configuration rejected: %s\n', ...
                ME.message);

            rows(end+1,:) = { ...
                caseName,'RK4',h,toc(timer), ...
                Inf,Inf,Inf,Inf,false};

        end

    end

end

results = cell2table(rows,'VariableNames',{ ...
    'Case','Solver','Step_s','Time_s', ...
    'StateError_K','OutputError_K', ...
    'EnergyResidual_J','RelativeEnergyResidual','Passed'});

fprintf('\n========== NUMERICAL VERIFICATION RESULTS ==========\n');

disp(results);

validSteps = [];

for h = stepSizes

    idx = strcmp(results.Solver,'RK4') & ...
        results.Step_s == h;

    if sum(idx) == 2 && all(results.Passed(idx))
        validSteps(end+1) = h;
    end

end

if isempty(validSteps)

    selectedStep = NaN;

    fprintf('\nNO RK4 STEP PASSED BOTH CASES\n');

else

    selectedStep = max(validSteps);

    fprintf('\nSELECTED VERIFIED RK4 STEP: %.6f s\n', ...
        selectedStep);

end

writetable(results,fullfile(outDir, ...
    'numerical_verification.csv'));

save(fullfile(outDir,'numerical_results.mat'), ...
    'results','references','selectedStep', ...
    'tolState','tolReference','stepSizes','p', ...
    '-v7.3');

fprintf('\nNUMERICAL VERIFICATION COMPLETED\n');

end


function Z = solveHistory(p,U,x0,Ts,method,rtol,h)

N = size(U,1);

Z = zeros(N,12);

z = [x0(:);0;0;0];

Z(1,:) = z.';

if strcmp(method,'ode15s')

    opt = odeset( ...
        'RelTol',rtol, ...
        'AbsTol',[repmat(rtol/10,9,1); ...
        1e-4;1e-4;1e-4]);

else

    nsub = round(Ts/h);

    assert(abs(nsub*h-Ts) < 1e-10);

end

for k = 1:N-1

    u = U(k,:).';

    t0 = (k-1)*Ts;

    rhs = @(t,v) augmentedRHS(t,v,u,p);

    if strcmp(method,'ode15s')

        [~,sol] = ode15s(rhs,[t0 t0+Ts],z,opt);

        z = sol(end,:).';

    else

        for j = 1:nsub

            t = t0+(j-1)*h;

            k1 = rhs(t,z);

            k2 = rhs(t+h/2,z+h*k1/2);

            k3 = rhs(t+h/2,z+h*k2/2);

            k4 = rhs(t+h,z+h*k3);

            z = z+h/6*(k1+2*k2+2*k3+k4);

            assert(all(isfinite(z)), ...
                'Non-finite RK4 state.');

            assert(max(abs(z(1:9))) < 1e4, ...
                'Unstable temperature state.');

        end

    end

    Z(k+1,:) = z.';

end

end


function dz = augmentedRHS(t,z,u,p)

x = z(1:9);

dx = greenhouse_ode_7state_fixed(t,x,u,p);

Tin = x(1);
TpcmSensor = x(7);
Tw = x(8);
Tfloor = x(9);

Tout = u(1);
I = u(2);

width = max(p(12),1e-3);

Cpcm = max(p(9)+ ...
    p(10)/(sqrt(pi)*width)* ...
    exp(-((TpcmSensor-p(11))/width)^2),1e-6);

qPCM = Cpcm*dx(2);

% External heat flux contributions

q = [
    p(2)*(Tout-Tin);
    p(3)*I;
    p(25)*I;
    p(31)*I;
    p(22)*(20-Tin);
    p(28)*(Tout-Tfloor);
    p(17:20).*(Tw-x(3:6))
];

qExternal = sum(q);

qAbsolute = sum(abs(q));

dz = [dx(:);qPCM;qExternal;qAbsolute];

end


function Y = outputs(Z,p)

alpha = min(max(p(24),0),1);

Y = [ ...
    Z(:,1), ...
    alpha*Z(:,2)+(1-alpha)*Z(:,7), ...
    Z(:,3:6)];

end


function [maxResidual,relative] = energyBalance(Z,p)

idx = [1 3 4 5 6 9];

capacity = p([1 13 14 15 16 27]);

deltaT = Z(:,idx)-Z(1,idx);

sensibleEnergy = deltaT*capacity(:);

pcmEnergy = Z(:,10);

externalEnergy = Z(:,11);

residual = sensibleEnergy+pcmEnergy-externalEnergy;

maxResidual = max(abs(residual));

scale = max(1,max(abs(Z(:,12))));

relative = maxResidual/scale;

end
