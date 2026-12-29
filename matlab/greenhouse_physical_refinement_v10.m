function greenhouse_physical_refinement_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

outDir = fullfile(refRoot,'uq_candidate17');

V = load(fullfile(outDir,'temporal_validation.mat'));

outFile = fullfile(outDir,'physical_refinement.mat');

assert(~isfile(outFile), ...
    'Physical refinement already exists.');

p = V.pPhysical(:);
U = V.U;
x0 = V.x0(:);

Ts = 10;

stepSizes = [10 5 2.5 1.25 0.625 0.3125];

tolReference = 1e-4;
tolState = 0.005;
tolOutput = 0.005;
tolEnergy = 1e-3;

fprintf('\n========== PHYSICAL MODEL REFINEMENT ==========\n');

fprintf('Historical observations: %d\n',size(U,1));

%% High-accuracy augmented reference

timer = tic;

[Zref,Yref] = simulateTrajectory( ...
    p,U,x0,Ts,Ts,true);

refSeconds = toc(timer);

referenceStateError = max( ...
    abs(Zref(:,1:9)-V.Xall{2}),[],'all');

referenceOutputError = max( ...
    abs(Yref-V.Yall{2}),[],'all');

fprintf('Reference time: %.6f s\n',refSeconds);

fprintf('Reference state difference: %.12e K\n', ...
    referenceStateError);

fprintf('Reference output difference: %.12e K\n', ...
    referenceOutputError);

assert(referenceStateError<=tolReference);
assert(referenceOutputError<=tolReference);

[refEnergyError,refAbsoluteError] = ...
    energyClosure(Zref,p,x0);

fprintf('Reference energy closure: %.12e\n', ...
    refEnergyError);

assert(refEnergyError<=tolEnergy);

%% Timestep refinement

rows = {};
trajectories = cell(numel(stepSizes),1);

selectedStep = NaN;

energyScale = max(1,max(abs(Zref(:,10:12)),[],1));

for k = 1:numel(stepSizes)

    h = stepSizes(k);

    fprintf('\n========== RK4 STEP %.6f s ==========\n',h);

    timer = tic;

    [Z,Y] = simulateTrajectory( ...
        p,U,x0,Ts,h,false);

    elapsed = toc(timer);

    finite = all(isfinite(Z),'all') && ...
             all(isfinite(Y),'all');

    if finite

        stateError = max( ...
            abs(Z(:,1:9)-Zref(:,1:9)),[],'all');

        outputError = max(abs(Y-Yref),[],'all');

        energyTrajectoryError = max( ...
            abs(Z(:,10:12)-Zref(:,10:12)) ...
            ./energyScale,[],'all');

        [energyError,absoluteError] = ...
            energyClosure(Z,p,x0);

    else

        stateError = Inf;
        outputError = Inf;
        energyTrajectoryError = Inf;
        energyError = Inf;
        absoluteError = Inf;

    end

    passed = finite && ...
        stateError<=tolState && ...
        outputError<=tolOutput && ...
        energyError<=tolEnergy && ...
        energyTrajectoryError<=tolEnergy;

    fprintf('Time: %.6f s\n',elapsed);

    fprintf('State error: %.12e K\n',stateError);
    fprintf('Output error: %.12e K\n',outputError);

    fprintf('Absolute energy closure: %.12e J\n', ...
        absoluteError);

    fprintf('Relative energy closure: %.12e\n', ...
        energyError);

    fprintf('Energy trajectory difference: %.12e\n', ...
        energyTrajectoryError);

    fprintf('Passed: %d\n',passed);

    rows(end+1,:) = {
        h,elapsed,stateError,outputError, ...
        absoluteError,energyError, ...
        energyTrajectoryError,passed
    };

    trajectories{k} = struct('Z',Z,'Y',Y);

    if passed && isnan(selectedStep)
        selectedStep = h;
    end

end

results = cell2table(rows,'VariableNames',{
    'Step_s','Time_s','StateError_K', ...
    'OutputError_K','EnergyClosure_J', ...
    'RelativeEnergyClosure', ...
    'RelativeEnergyTrajectoryError','Passed'});

disp(results);

fprintf('\nSELECTED RK4 STEP: %.6f s\n',selectedStep);

%% Save verification evidence

save(outFile, ...
    'p','U','x0','Ts', ...
    'Zref','Yref','results','trajectories', ...
    'selectedStep','stepSizes', ...
    'tolReference','tolState','tolOutput','tolEnergy', ...
    'referenceStateError','referenceOutputError', ...
    'refEnergyError','refAbsoluteError', ...
    'refSeconds','-v7.3');

writetable(results,fullfile(outDir, ...
    'physical_refinement.csv'));

assert(isfinite(selectedStep), ...
    'No tested RK4 step met the required tolerance.');

fprintf('\nPHYSICAL TIMESTEP VERIFICATION COMPLETED\n');

end


function [Z,Y] = simulateTrajectory( ...
    p,U,x0,Ts,h,adaptive)

N = size(U,1);

Z = nan(N,12);
Y = nan(N,6);

z = [x0;0;0;0];

nsub = round(Ts/h);

assert(abs(nsub*h-Ts)<1e-10);

opt = odeset( ...
    'RelTol',1e-11, ...
    'AbsTol',[1e-12*ones(9,1);1e-6*ones(3,1)]);

for i = 1:N

    t = (i-1)*Ts;
    u = U(i,:).';

    [~,y] = greenhouse_ode_7state_fixed( ...
        t,z(1:9),u,p);

    Z(i,:) = z.';
    Y(i,:) = y.';

    if i==N
        break;
    end

    if adaptive

        rhs = @(tt,zz) augmentedRHS(tt,zz,u,p);

        [~,sol] = ode15s(rhs,[t,t+Ts],z,opt);

        z = sol(end,:).';

    else

        for j = 1:nsub

            tt = t+(j-1)*h;

            k1 = augmentedRHS(tt,z,u,p);

            k2 = augmentedRHS( ...
                tt+h/2,z+h*k1/2,u,p);

            k3 = augmentedRHS( ...
                tt+h/2,z+h*k2/2,u,p);

            k4 = augmentedRHS( ...
                tt+h,z+h*k3,u,p);

            z = z+h/6*(k1+2*k2+2*k3+k4);

            if any(~isfinite(z)) || ...
                    max(abs(z(1:9)))>1e6

                return;

            end

        end

    end

end

end


function dz = augmentedRHS(t,z,u,p)

x = z(1:9);

dx = greenhouse_ode_7state_fixed(t,x,u,p);

%% PCM heat flow

Qpcm = p(4)*(x(1)-x(2)) + ...
       p(25)*u(2) + ...
       p(30)*(x(9)-x(2));

%% External energy contributions

Qexternal = [
    p(2)*(u(1)-x(1))
    p(3)*u(2)
    p(22)*(20-x(1))
    p(28)*(u(1)-x(9))
    p(31)*u(2)
    p(25)*u(2)
    p(17:20).*(x(8)-x(3:6))
];

dz = [
    dx
    Qpcm
    sum(Qexternal)
    sum(abs(Qexternal))
];

end


function [relativeError,absoluteError] = ...
    energyClosure(Z,p,x0)

Eair = p(1)*(Z(:,1)-x0(1));

Egravel = ...
    (Z(:,3:6)-x0(3:6).')*p(13:16);

Efloor = p(27)*(Z(:,9)-x0(9));

Epcm = Z(:,10);

Eexternal = Z(:,11);
Eabsolute = Z(:,12);

residual = Eair+Egravel+Efloor+Epcm-Eexternal;

absoluteError = max(abs(residual));

relativeError = max( ...
    abs(residual)./max(1,Eabsolute));

end
