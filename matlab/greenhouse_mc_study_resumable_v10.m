function greenhouse_mc_study_resumable_v10(refRoot,seed)

validateattributes(seed,{'numeric'}, ...
    {'scalar','integer','nonnegative'});

sourceDir = fullfile(refRoot,'uq_candidate17');

S = load(fullfile(sourceDir,'uq_specification.mat'));

D = load(fullfile(sourceDir,'uq_domain_verification.mat'));

R = load(fullfile(sourceDir,'physical_refinement.mat'));

V = load(fullfile(sourceDir,'qoi_gpu_verification.mat'));

N = 10000;

sizes = [200 1000 1500 5000 10000];

batchSize = 2000;

h = D.selectedStep;

Ts = R.Ts;

U = R.U;
x0 = R.x0;

startRow = V.startRow;

variant = 'fma';

tolerance = [0.5 0.5 0.5 0.5 5 5 5 0.25];

assert(isfinite(h));

%% Separate study directory

base = fullfile(refRoot,'mc_candidate17_v10_resumable');

outDir = fullfile(base,sprintf('seed_%d',seed));

if ~isfolder(outDir)
    mkdir(outDir);
end

inputFile = fullfile(outDir,'inputs.mat');

outFile = fullfile(outDir,'mc_results.mat');

% Reports are regenerated from verified checkpoints.

%% Reproducible independent uniform sampling

rng(seed,'twister');

n = numel(S.names);

random01 = rand(N,n);

Qinputs = S.lower(:).' + ...
    random01.*(S.upper(:).'-S.lower(:).');

P = repmat(S.pNominal(:).',N,1);

for k = 1:n

    ids = S.groups{k};

    if strcmp(S.transforms{k},'multiply')

        P(:,ids) = P(:,ids).*Qinputs(:,k);

    elseif strcmp(S.transforms{k},'add')

        P(:,ids) = P(:,ids)+Qinputs(:,k);

    else

        error('Unsupported input transform.');

    end

end

assert(all(P>=S.pLower.'-1e-10,'all'));
assert(all(P<=S.pUpper.'+1e-10,'all'));

%% Preserve complete inputs before computation

researchManifest = fileread(fullfile(sourceDir, ...
    'STAGE6_SHA256SUMS'));

softwareManifest = fileread(fullfile(sourceDir, ...
    'STAGE6_SOFTWARE_SHA256SUMS'));

%% Open and lock the checkpoint job

opts.batchSize = batchSize;
opts.gpuIndex = 1;

opts.metadata = {
    seed,N,sizes,tolerance, ...
    researchManifest,softwareManifest
};

opts.checkpointSources = {
    [mfilename('fullpath') '.m']
};

[state,checkpointGuard] = greenhouse_mc_checkpoint_v10( ...
    'open',fullfile(outDir,'checkpoint'), ...
    P,U,x0,Ts,h,startRow,variant,opts);

% The guard remains alive until this study exits.

save(inputFile, ...
    'P','random01','Qinputs', ...
    'U','x0','h','Ts','startRow', ...
    'seed','N','sizes','batchSize','variant', ...
    'tolerance','researchManifest', ...
    'softwareManifest','-v7.3');

fprintf('Study inputs preserved.\\n');

%% Primary verified GPU

d = gpuDevice(1);

assert(contains(d.Name,'M6000'), ...
    'GPU mapping changed; expected Quadro M6000.');

fprintf('\n========== MONTE CARLO STUDY ==========\n');

fprintf('Seed: %d\n',seed);
fprintf('Realizations: %d\n',N);
fprintf('Random groups: %d\n',n);

fprintf('GPU: %s\n',d.Name);
fprintf('Precision: FP64\n');
fprintf('Variant: %s\n',variant);
fprintf('RK4 step: %.6f s\n',h);

%% Batched Monte Carlo with validated recovery

[Q,diagnostics,info] = greenhouse_mc_checkpoint_v10( ...
    'run',state);

energyClosure = diagnostics.EnergyClosure;
finite = diagnostics.Finite;

computeSeconds = info.computeSeconds;
wallSeconds = info.wallSeconds;
nRecovered = info.resumedBlocks;

%% Statistics for nested sample sizes

rows = {};

previous = nan(3,8);

for m = 1:numel(sizes)

    count = sizes(m);

    X = Q(1:count,:);

    for j = 1:8

        values = X(:,j);

        mu = mean(values);
        sigma = std(values,0);

        sem = sigma/sqrt(count);

        meanHalfWidth = 1.95996398454*sem;

        ordered = sort(values);

        % Linear empirical quantiles (type 7)

        probs = [0.025 0.5 0.975];

        ranks = 1+(count-1)*probs;

        quantiles = interp1( ...
            (1:count).',ordered,ranks,'linear');

        qLow = quantiles(1);
        qMedian = quantiles(2);
        qHigh = quantiles(3);

        [L025,U025] = orderStatisticCI( ...
            ordered,0.025);

        [L975,U975] = orderStatisticCI( ...
            ordered,0.975);

        quantileError025 = max( ...
            abs(qLow-L025),abs(U025-qLow));

        quantileError975 = max( ...
            abs(qHigh-L975),abs(U975-qHigh));

        delta = abs( ...
            [mu;qLow;qHigh]-previous(:,j));

        precisionPass = ...
            meanHalfWidth<=tolerance(j) && ...
            quantileError025<=tolerance(j) && ...
            quantileError975<=tolerance(j);

        changePass = all(delta<=tolerance(j));

        rows(end+1,:) = {
            seed,count, ...
            S.qoiNames{j},S.qoiUnits{j}, ...
            mu,sigma,sem, ...
            mu-meanHalfWidth,mu+meanHalfWidth, ...
            meanHalfWidth, ...
            qLow,qMedian,qHigh, ...
            L025,U025,L975,U975, ...
            quantileError025,quantileError975, ...
            delta(1),delta(2),delta(3), ...
            tolerance(j),precisionPass,changePass
        };

        previous(:,j) = [mu;qLow;qHigh];

    end

end

stats = cell2table(rows,'VariableNames',{
    'Seed','N','QoI','Unit', ...
    'Mean','STD','SEM', ...
    'Mean_CI95_Low','Mean_CI95_High', ...
    'Mean_HalfWidth', ...
    'Q025','Median','Q975', ...
    'Q025_CI_Low','Q025_CI_High', ...
    'Q975_CI_Low','Q975_CI_High', ...
    'Q025_ErrorBound','Q975_ErrorBound', ...
    'Delta_Mean','Delta_Q025','Delta_Q975', ...
    'Tolerance','PrecisionPassed','ChangePassed'});

%% Display final ensemble statistics

fprintf('\n========== MONTE CARLO RESULTS ==========\n');

disp(stats(stats.N==N,{
    'QoI','Mean','STD','Median','Q025','Q975', ...
    'PrecisionPassed','ChangePassed'}));

fprintf('\n========== SAMPLE SIZE SUMMARY ==========\n');

for count = sizes

    subset = stats(stats.N==count,:);

    fprintf('N=%d | Precision %d/8 | Change %d/8\n', ...
        count, ...
        nnz(subset.PrecisionPassed), ...
        nnz(subset.ChangePassed));

end

fprintf('\nMaximum energy closure: %.12e\n', ...
    max(energyClosure));

fprintf('Compute time, including recovered blocks: %.6f s\n', ...
    computeSeconds);

fprintf('Current wall time: %.6f s\n',wallSeconds);

fprintf('Recovered blocks: %d\n',nRecovered);

%% Preserve complete Monte Carlo evidence

save(outFile, ...
    'P','Qinputs','Q','stats', ...
    'energyClosure','finite','seed', ...
    'sizes','tolerance','h','Ts','variant', ...
    'computeSeconds','wallSeconds','nRecovered', ...
    '-v7.3');

writetable(stats,fullfile(outDir, ...
    'convergence_statistics.csv'));

resultTable = array2table(Q, ...
    'VariableNames',S.qoiNames(:).');

writetable(resultTable,fullfile(outDir, ...
    'qoi_samples.csv'));

inputTable = array2table(Qinputs, ...
    'VariableNames',S.names(:).');

writetable(inputTable,fullfile(outDir, ...
    'random_inputs.csv'));

fprintf('\nMONTE CARLO STUDY COMPLETED\n');

end


function [L,U] = orderStatisticCI(ordered,p)

n = numel(ordered);

k = (0:n).';

% Exact binomial rank probabilities without
% requiring the Statistics Toolbox.

logProb = gammaln(n+1)-gammaln(k+1) ...
    -gammaln(n-k+1) ...
    +k*log(p)+(n-k)*log1p(-p);

prob = exp(logProb);

prob = prob/sum(prob);

cdf = cumsum(prob);

lowerRank = find(cdf>=0.025,1)-1;

upperRank = find(cdf>=0.975,1);

if lowerRank<1

    L = -Inf;

else

    L = ordered(lowerRank);

end

if upperRank>n

    U = Inf;

else

    U = ordered(upperRank);

end

end
