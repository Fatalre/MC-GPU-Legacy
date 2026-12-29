function greenhouse_identifiability_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

B = load(fullfile(refRoot, ...
    'uq_candidate17','temporal_baseline.mat'));

p = B.p;
U = B.U;
x0 = B.x0;
Ts = B.Ts;

params = F.params;

free = find(~params.Fixed);

lower = params.Lower;
upper = params.Upper;

% Physical restriction on leakage coefficient
lower(22) = max(0,lower(22));

scales = max(abs(p),1e-12);

% Q0 is close to zero; use an explicit diagnostic scale
scales(22) = max(abs(p(22)),1);

sigma = std(B.Yexp,0,1);

sigma(sigma==0) = 1;

N = size(U,1);

S = zeros(N*6,numel(free));

Sfine = zeros(size(S));

eps1 = 1e-3;
eps2 = 5e-4;

rows = {};

fprintf('\n========== IDENTIFIABILITY AUDIT ==========\n');

fprintf('Calibration samples: %d\n',N);

fprintf('Free parameters: %d\n',numel(free));

for j = 1:numel(free)

    k = free(j);

    fprintf('\n[%d/%d] %s\n',j,numel(free), ...
        char(params.Name(k)));

    timer = tic;

    [v1,scheme1] = derivative( ...
        p,k,scales(k),eps1,lower,upper, ...
        U,x0,Ts,B.Yref,sigma);

    [v2,scheme2] = derivative( ...
        p,k,scales(k),eps2,lower,upper, ...
        U,x0,Ts,B.Yref,sigma);

    S(:,j) = v1;

    Sfine(:,j) = v2;

    sensitivity = norm(v2);

    absDifference = norm(v2-v1);

    relDifference = absDifference/max(sensitivity,1e-12);

    fprintf('Sensitivity norm: %.12e\n',sensitivity);

    fprintf('Derivative refinement difference: %.12e\n', ...
        relDifference);

    fprintf('Difference schemes: %s / %s\n', ...
        scheme1,scheme2);

    rows(end+1,:) = {
        char(params.Name(k)),p(k),scales(k), ...
        scheme1,scheme2,sensitivity, ...
        absDifference,relDifference,toc(timer)};

end

results = cell2table(rows,'VariableNames',{
    'Parameter','NominalValue','ParameterScale', ...
    'Scheme_Coarse','Scheme_Fine','SensitivityNorm', ...
    'AbsoluteDifference','RelativeDifference','Time_s'});

%% Local singular-value analysis

[~,D,V] = svd(Sfine,'econ');

singularValues = diag(D);

relativeSpectrum = singularValues/singularValues(1);

derivativeDifference = norm(Sfine-S,2);

fprintf('\n========== SINGULAR VALUE ANALYSIS ==========\n');

disp(singularValues);

fprintf('Largest singular value: %.12e\n', ...
    singularValues(1));

fprintf('Smallest singular value: %.12e\n', ...
    singularValues(end));

fprintf('Condition number: %.12e\n', ...
    singularValues(1)/singularValues(end));

fprintf('Derivative refinement difference norm: %.12e\n', ...
    derivativeDifference);

threshold = max( ...
    1e-6*singularValues(1),derivativeDifference);

diagnosticRank = nnz(singularValues>threshold);

fprintf('Diagnostic resolved rank: %d / %d\n', ...
    diagnosticRank,numel(free));

%% Sensitivity-column similarity

columnNorms = vecnorm(Sfine,2,1);

denominator = columnNorms.'*columnNorms;

similarity = (Sfine.'*Sfine)./denominator;

similarity(denominator==0) = NaN;

pairs = {};

for i = 1:numel(free)

    for j = i+1:numel(free)

        if abs(similarity(i,j))>=0.95

            pairs(end+1,:) = {
                char(params.Name(free(i))), ...
                char(params.Name(free(j))), ...
                similarity(i,j)};

        end

    end

end

fprintf('\n========== PARAMETER SENSITIVITY ==========\n');

disp(sortrows(results,'SensitivityNorm','descend'));

pairTable = cell2table(pairsOrEmpty(pairs), ...
    'VariableNames',{
    'Parameter1','Parameter2','SensitivitySimilarity'});

fprintf('\n========== SIMILAR SENSITIVITY COLUMNS ==========\n');

disp(pairTable);

outDir = fullfile(refRoot,'uq_candidate17');

writetable(results,fullfile(outDir, ...
    'parameter_sensitivity.csv'));

writetable(pairTable,fullfile(outDir, ...
    'parameter_sensitivity_pairs.csv'));

spectrum = table( ...
    (1:numel(singularValues)).', ...
    singularValues,relativeSpectrum, ...
    'VariableNames',{
    'Index','SingularValue','RelativeSingularValue'});

writetable(spectrum,fullfile(outDir, ...
    'identifiability_spectrum.csv'));

save(fullfile(outDir,'identifiability.mat'), ...
    'results','pairTable','S','Sfine','V', ...
    'singularValues','relativeSpectrum', ...
    'diagnosticRank','derivativeDifference', ...
    'free','scales','sigma','eps1','eps2', ...
    '-v7.3');

fprintf('\nIDENTIFIABILITY AUDIT COMPLETED\n');

end


function [v,scheme] = derivative( ...
    p,k,scale,epsilon,lower,upper,U,x0,Ts,Y0,sigma)

delta = epsilon*scale;

pa = p;
pb = p;

if p(k)-delta>=lower(k) && ...
        p(k)+delta<=upper(k)

    pa(k) = p(k)+delta;

    pb(k) = p(k)-delta;

    Ya = simulateAdaptive(pa,U,x0,Ts);

    Yb = simulateAdaptive(pb,U,x0,Ts);

    diffY = (Ya-Yb)/(2*epsilon);

    scheme = 'central';

elseif p(k)+2*delta<=upper(k)

    pa(k) = p(k)+delta;

    pb(k) = p(k)+2*delta;

    Ya = simulateAdaptive(pa,U,x0,Ts);

    Yb = simulateAdaptive(pb,U,x0,Ts);

    diffY = (-3*Y0+4*Ya-Yb)/(2*epsilon);

    scheme = 'forward';

elseif p(k)-2*delta>=lower(k)

    pa(k) = p(k)-delta;

    pb(k) = p(k)-2*delta;

    Ya = simulateAdaptive(pa,U,x0,Ts);

    Yb = simulateAdaptive(pb,U,x0,Ts);

    diffY = (3*Y0-4*Ya+Yb)/(2*epsilon);

    scheme = 'backward';

else

    error('Cannot perturb parameter %d within bounds.',k);

end

normalized = diffY./sigma/sqrt(size(U,1));

v = normalized(:);

end


function Y = simulateAdaptive(p,U,x0,Ts)

N = size(U,1);

Y = zeros(N,6);

x = x0(:);

opt = odeset('RelTol',1e-10,'AbsTol',1e-11);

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


function C = pairsOrEmpty(C)

if isempty(C)
    C = cell(0,3);
end

end
