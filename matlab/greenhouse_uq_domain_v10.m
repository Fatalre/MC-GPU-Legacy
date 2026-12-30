function greenhouse_uq_domain_v10(refRoot)
addpath(fullfile(refRoot,'matlab'),'-begin');

outDir = fullfile(refRoot,'uq_candidate17');

S = load(fullfile(outDir,'uq_specification.mat'));
R = load(fullfile(outDir,'physical_refinement.mat'));

outFile = fullfile(outDir,'uq_domain_verification.mat');

assert(~isfile(outFile), ...
    'UQ domain verification already exists.');

caseDir = fullfile(outDir,'domain_checkpoints');

if ~isfolder(caseDir)
    mkdir(caseDir);
end

U = R.U;
x0 = R.x0(:);
Ts = R.Ts;

pNominal = S.pNominal(:);

n = numel(S.names);

stepSizes = [2.5 1.25 0.625];

tolState = R.tolState;
tolOutput = R.tolOutput;
tolEnergy = R.tolEnergy;

%% Deterministic stress scenarios

Q = S.nominal(:).';

labels = {'Nominal'};

for k = 1:n

    q = S.nominal(:).';
    q(k) = S.lower(k);

    Q(end+1,:) = q;
    labels{end+1,1} = [S.names{k} '_Lower'];

    q = S.nominal(:).';
    q(k) = S.upper(k);

    Q(end+1,:) = q;
    labels{end+1,1} = [S.names{k} '_Upper'];

end

Q(end+1,:) = S.lower(:).';
labels{end+1,1} = 'AllLower';

Q(end+1,:) = S.upper(:).';
labels{end+1,1} = 'AllUpper';

%% Low capacity with high heat-transfer coefficients

q = S.upper(:).';

q(1) = S.lower(1);
q(2) = S.lower(2);
q(3) = S.lower(3);

Q(end+1,:) = q;
labels{end+1,1} = 'LowCapacityHighTransferLowTm';

q(3) = S.upper(3);

Q(end+1,:) = q;
labels{end+1,1} = 'LowCapacityHighTransferHighTm';

% Remove duplicated scenarios

[Q,ids] = unique(Q,'rows','stable');

labels = labels(ids);

Ncases = size(Q,1);

P = zeros(Ncases,numel(pNominal));

for i = 1:Ncases

    p = pNominal;

    for k = 1:n

        idx = S.groups{k};

        if strcmp(S.transforms{k},'multiply')

            p(idx) = pNominal(idx).*Q(i,k);

        elseif strcmp(S.transforms{k},'add')

            p(idx) = pNominal(idx)+Q(i,k);

        else

            error('Unsupported transform.');

        end

    end

    P(i,:) = p.';

end

assert(all(P>=S.pLower.'-1e-10,'all'));
assert(all(P<=S.pUpper.'+1e-10,'all'));

fprintf('\n========== UQ DOMAIN VERIFICATION ==========\n');

fprintf('Deterministic scenarios: %d\n',Ncases);
fprintf('Random sampling: NO\n');

fprintf('Historical observations: %d\n',size(U,1));

fprintf('Tested steps:\n');
disp(stepSizes);

%% CPU verification with per-case checkpoints

rows = {};

for i = 1:Ncases

    fprintf('\n========== CASE %d/%d ==========\n', ...
        i,Ncases);

    fprintf('%s\n',labels{i});

    p = P(i,:).';

    caseFile = fullfile(caseDir, ...
        sprintf('case_%03d.mat',i));

    if isfile(caseFile)

        C = load(caseFile);

        assert(isequal(C.p,p));
        assert(isequal(C.U,U));
        assert(isequal(C.x0,x0));
        assert(isequal(C.Ts,Ts));
        assert(isequal(C.stepSizes,stepSizes));
        assert(isequal(C.tolState,tolState));
        assert(isequal(C.tolOutput,tolOutput));
        assert(isequal(C.tolEnergy,tolEnergy));

        rows = [rows;C.caseRows];

        fprintf('Case recovered from checkpoint.\n');

        continue;

    end

    %% Adaptive reference

    timer = tic;

    [Zref,Yref] = simulateTrajectory( ...
        p,U,x0,Ts,Ts,true);

    refSeconds = toc(timer);

    assert(all(isfinite(Zref),'all'));
    assert(all(isfinite(Yref),'all'));

    [refClosure,~] = energyClosure(Zref,p,x0);

    assert(refClosure<=tolEnergy);

    energyScale = max( ...
        1,max(abs(Zref(:,10:12)),[],1));

    fprintf('Reference time: %.6f s\n',refSeconds);

    fprintf('Reference energy closure: %.12e\n', ...
        refClosure);

    caseRows = {};

    trajectories = cell(numel(stepSizes),1);

    %% RK4 comparisons

    for k = 1:numel(stepSizes)

        h = stepSizes(k);

        timer = tic;

        [Z,Y] = simulateTrajectory( ...
            p,U,x0,Ts,h,false);

        elapsed = toc(timer);

        finite = all(isfinite(Z),'all') && ...
                 all(isfinite(Y),'all');

        if finite

            stateError = max( ...
                abs(Z(:,1:9)-Zref(:,1:9)),[],'all');

            outputError = max( ...
                abs(Y-Yref),[],'all');

            energyTrajectoryError = max( ...
                abs(Z(:,10:12)-Zref(:,10:12)) ...
                ./energyScale,[],'all');

            [energyError,~] = energyClosure(Z,p,x0);

        else

            stateError = Inf;
            outputError = Inf;
            energyTrajectoryError = Inf;
            energyError = Inf;

        end

        passed = finite && ...
            stateError<=tolState && ...
            outputError<=tolOutput && ...
            energyError<=tolEnergy && ...
            energyTrajectoryError<=tolEnergy;

        fprintf(['Step %.3f s | State %.6e K | ' ...
            'Output %.6e K | Energy %.6e | Pass %d\n'], ...
            h,stateError,outputError,energyError,passed);

        caseRows(end+1,:) = {
            i,labels{i},h,refSeconds,elapsed, ...
            stateError,outputError,energyError, ...
            energyTrajectoryError,passed
        };

        trajectories{k} = struct('Z',Z,'Y',Y);

    end

    %% Preserve completed case

    temporaryFile = [caseFile '.tmp.mat'];

    save(temporaryFile, ...
        'p','U','x0','Ts','stepSizes', ...
        'tolState','tolOutput','tolEnergy', ...
        'Zref','Yref','trajectories', ...
        'caseRows','refSeconds','refClosure', ...
        '-v7.3');

    [ok,msg] = movefile(temporaryFile,caseFile);

    assert(ok,msg);

    fprintf('Case checkpoint saved.\n');

    rows = [rows;caseRows];

end

%% Aggregate verification results

results = cell2table(rows,'VariableNames',{
    'CaseID','Scenario','Step_s', ...
    'ReferenceTime_s','RK4Time_s', ...
    'StateError_K','OutputError_K', ...
    'EnergyClosure','EnergyTrajectoryError','Passed'});

summaryRows = {};

selectedStep = NaN;

for k = 1:numel(stepSizes)

    h = stepSizes(k);

    idx = results.Step_s==h;

    r = results(idx,:);

    assert(height(r)==Ncases);

    allPassed = all(r.Passed);

    summaryRows(end+1,:) = {
        h,Ncases,nnz(r.Passed), ...
        max(r.StateError_K), ...
        max(r.OutputError_K), ...
        max(r.EnergyClosure), ...
        max(r.EnergyTrajectoryError), ...
        allPassed
    };

    if allPassed && isnan(selectedStep)

        selectedStep = h;

    end

end

summary = cell2table(summaryRows,'VariableNames',{
    'Step_s','Cases','PassedCases', ...
    'MaxStateError_K','MaxOutputError_K', ...
    'MaxEnergyClosure','MaxEnergyTrajectoryError', ...
    'AllPassed'});

fprintf('\n========== DOMAIN VERIFICATION SUMMARY ==========\n');

disp(summary);

fprintf('Selected tested-domain RK4 step: %.6f s\n', ...
    selectedStep);

save(outFile, ...
    'Q','P','labels','results','summary', ...
    'selectedStep','stepSizes','pNominal', ...
    'tolState','tolOutput','tolEnergy', ...
    '-v7.3');

writetable(results,fullfile(outDir, ...
    'uq_domain_verification.csv'));

writetable(summary,fullfile(outDir, ...
    'uq_domain_summary.csv'));

assert(isfinite(selectedStep), ...
    'No tested RK4 step passed every stress scenario.');

fprintf('\nUQ DOMAIN CPU VERIFICATION COMPLETED\n');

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
