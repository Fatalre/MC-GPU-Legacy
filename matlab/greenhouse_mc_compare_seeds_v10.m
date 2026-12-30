function greenhouse_mc_compare_seeds_v10(refRoot)

base = fullfile(refRoot,'mc_candidate17_v10');

seeds = [31001 31002 31003];

outFile = fullfile(base,'seed_comparison.mat');

assert(~isfile(outFile), ...
    'Seed comparison already exists.');

studies = cell(numel(seeds),1);

fprintf('\n========== INDEPENDENT SEED COMPARISON ==========\n');

for i = 1:numel(seeds)

    file = fullfile(base, ...
        sprintf('seed_%d',seeds(i)), ...
        'mc_results.mat');

    assert(isfile(file), ...
        'Monte Carlo ensemble is missing: %d',seeds(i));

    studies{i} = load(file);

    assert(studies{i}.seed==seeds(i));

    assert(all(studies{i}.finite));

    assert(all(studies{i}.energyClosure<=1e-3));

    assert(all(isfinite(studies{i}.Q),'all'));

    fprintf('Seed %d verified: %d samples\n', ...
        seeds(i),size(studies{i}.Q,1));

end

sizes = studies{1}.sizes;

reference = studies{1}.stats;

names = reference.QoI(reference.N==sizes(end));

nQoI = numel(names);

for i = 2:numel(seeds)

    assert(isequal(studies{i}.sizes,sizes));

    assert(isequal(studies{i}.tolerance, ...
        studies{1}.tolerance));

    assert(isequal(studies{i}.h,studies{1}.h));

    assert(strcmp(studies{i}.variant, ...
        studies{1}.variant));

end

%% Compare every nested sample size

rows = {};

summaryRows = {};

for N = sizes

    block = {};

    for j = 1:nQoI

        meanValues = zeros(numel(seeds),1);
        stdValues = zeros(numel(seeds),1);

        lowValues = zeros(numel(seeds),1);
        medianValues = zeros(numel(seeds),1);
        highValues = zeros(numel(seeds),1);

        precision = false(numel(seeds),1);
        change = false(numel(seeds),1);

        bounds025 = zeros(numel(seeds),1);
        bounds975 = zeros(numel(seeds),1);

        for i = 1:numel(seeds)

            stats = studies{i}.stats;

            idx = stats.N==N & ...
                strcmp(stats.QoI,names{j});

            assert(nnz(idx)==1);

            meanValues(i) = stats.Mean(idx);
            stdValues(i) = stats.STD(idx);

            lowValues(i) = stats.Q025(idx);

            medianValues(i) = stats.Median(idx);

            highValues(i) = stats.Q975(idx);

            precision(i) = stats.PrecisionPassed(idx);

            change(i) = stats.ChangePassed(idx);

            bounds025(i) = stats.Q025_ErrorBound(idx);

            bounds975(i) = stats.Q975_ErrorBound(idx);

            tol = stats.Tolerance(idx);

        end

        meanSpread = max(meanValues)-min(meanValues);

        stdSpread = max(stdValues)-min(stdValues);

        lowSpread = max(lowValues)-min(lowValues);

        highSpread = max(highValues)-min(highValues);

        passSeeds = ...
            meanSpread<=tol && ...
            lowSpread<=tol && ...
            highSpread<=tol;

        passed = all(precision) && ...
                 all(change) && ...
                 passSeeds;

        block(end+1,:) = {
            N,names{j}, ...
            mean(meanValues), ...
            mean(stdValues), ...
            mean(medianValues), ...
            mean(lowValues), ...
            mean(highValues), ...
            meanSpread,stdSpread,lowSpread,highSpread, ...
            max(bounds025),max(bounds975), ...
            tol,nnz(precision),nnz(change), ...
            passSeeds,passed
        };

    end

    rows = [rows;block];

    precisionAll = cell2mat(block(:,15))==numel(seeds);

    changeAll = cell2mat(block(:,16))==numel(seeds);

    acrossSeeds = cell2mat(block(:,17));

    allPass = cell2mat(block(:,18));

    summaryRows(end+1,:) = {
        N,nnz(precisionAll),nnz(changeAll), ...
        nnz(acrossSeeds),nnz(allPass),all(allPass)
    };

end

results = cell2table(rows,'VariableNames',{
    'N','QoI', ...
    'AverageMean','AverageSTD','AverageMedian', ...
    'AverageQ025','AverageQ975', ...
    'MeanSpread','STDSpread', ...
    'Q025Spread','Q975Spread', ...
    'MaxQ025ErrorBound','MaxQ975ErrorBound', ...
    'Tolerance','PrecisionPassedSeeds', ...
    'ChangePassedSeeds','SeedAgreement','AllPassed'});

summary = cell2table(summaryRows,'VariableNames',{
    'N','PrecisionPassedQoI','ChangePassedQoI', ...
    'SeedAgreementQoI','PassedQoI','AllPassed'});

fprintf('\n========== FINAL ENSEMBLE COMPARISON ==========\n');

disp(results(results.N==sizes(end),:));

fprintf('\n========== STATISTICAL CONVERGENCE ==========\n');

disp(summary);

% A selected size must pass together with every
% subsequently tested larger sample size.

selectedN = NaN;

for k = 1:height(summary)

    if all(summary.AllPassed(k:end))

        selectedN = summary.N(k);

        break;

    end

end

fprintf('Selected stable sample size: %.0f\n',selectedN);

%% Optional pooled empirical ensemble

Qpooled = [];

for i = 1:numel(seeds)

    Qpooled = [Qpooled;studies{i}.Q];

end

pooledRows = {};

for j = 1:nQoI

    x = Qpooled(:,j);

    z = sort(x);

    n = numel(x);

    q = interp1((1:n).',z, ...
        1+(n-1)*[0.025 0.5 0.975],'linear');

    pooledRows(end+1,:) = {
        names{j},n,mean(x),std(x,0), ...
        q(1),q(2),q(3)
    };

end

pooled = cell2table(pooledRows,'VariableNames',{
    'QoI','N','Mean','STD','Q025','Median','Q975'});

fprintf('\n========== POOLED ENSEMBLE ==========\n');

disp(pooled);

save(outFile, ...
    'seeds','sizes','results','summary', ...
    'selectedN','Qpooled','pooled','-v7.3');

writetable(results,fullfile(base, ...
    'seed_comparison.csv'));

writetable(summary,fullfile(base, ...
    'sample_size_summary.csv'));

writetable(pooled,fullfile(base, ...
    'pooled_statistics.csv'));

if isfinite(selectedN)

    fprintf('\nREPEATED-SEED CONVERGENCE CONFIRMED\n');

else

    fprintf('\nADDITIONAL SAMPLING REQUIRED\n');

end

end
