function verify_sobol_coverage_v120(outDir)

if ~isfolder(outDir)
    mkdir(outDir);
end

F = mc_sobol_benchmark_functions;

methods = ["mc","sobol"];

sizes = [256 1024];

R = 16;

H = 128;

alpha = 0.05;

indexNames = ["FirstOrder","TotalOrder","Interaction"];

rows = {};

raw = {};

fprintf('\n========== SOBOL INTERVAL COVERAGE ==========\n');

for f = 1:numel(F)

    D = F(f).D;

    exact = [
        F(f).firstOrder, ...
        F(f).totalOrder, ...
        F(f).interaction
    ];

    for method = methods

        for nIndex = 1:numel(sizes)

            N = sizes(nIndex);

            fprintf('\n%s | %s | N=%d | H=%d | R=%d\n', ...
                F(f).name,method,N,H,R);

            estimates = nan(D,3,H);

            lower = nan(D,3,H);

            upper = nan(D,3,H);

            available = false(D,3,H);

            covered = false(D,3,H);

            widths = nan(D,3,H);

            allSeeds = zeros(H,R);

            allIndices = zeros(D,3,R,H);

            timer = tic;

            for h = 1:H

                seeds = 820000 ...
                    + 100000*f ...
                    + 10000*nIndex ...
                    + (h-1)*R+(1:R);

                allSeeds(h,:) = seeds;

                S = zeros(D,1,R);

                ST = zeros(D,1,R);

                for r = 1:R

                    [U,M] = mc_sobol_design( ...
                        D,N,seeds(r),method);

                    Y = F(f).evaluate(U);

                    S(:,:,r) = ...
                        mc_sobol_first_order(U,Y,M);

                    ST(:,:,r) = ...
                        mc_sobol_total_order(U,Y,M);

                end

                allIndices(:,:,:,h) = cat( ...
                    2,S,ST,ST-S);

                A = mc_sobol_replicate_uncertainty( ...
                    S,ST,seeds,alpha);

                tables = {
                    A.firstOrder
                    A.totalOrder
                    A.interaction
                };

                for k = 1:3

                    T = tables{k};

                    estimates(:,k,h) = T.Estimate;

                    lower(:,k,h) = T.CI_Low;

                    upper(:,k,h) = T.CI_High;

                    valid = T.IntervalAvailable;

                    available(:,k,h) = valid;

                    covered(:,k,h) = valid & ...
                        T.CI_Low<=exact(:,k) & ...
                        T.CI_High>=exact(:,k);

                    widths(valid,k,h) = ...
                        T.CI_High(valid)-T.CI_Low(valid);

                end

                if mod(h,16)==0

                    fprintf('Experiments: %d/%d\n',h,H);

                end

            end

            elapsed = toc(timer);

            assert(numel(unique(allSeeds))==H*R);

            assert(all(isfinite(estimates),'all'));

            assert(all(isfinite(allIndices),'all'));

            assert(~any(covered & ~available,'all'));

            %% Aggregate coverage

            for d = 1:D

                for k = 1:3

                    valid = reshape( ...
                        available(d,k,:),H,1);

                    hit = reshape(covered(d,k,:),H,1);

                    w = reshape(widths(d,k,:),H,1);

                    est = reshape(estimates(d,k,:),H,1);

                    nAvailable = sum(valid);

                    nCovered = sum(hit);

                    if nAvailable>0

                        conditionalCoverage = ...
                            nCovered/nAvailable;

                        meanWidth = mean(w(valid));

                    else

                        conditionalCoverage = NaN;

                        meanWidth = NaN;

                    end

                    coverageAll = nCovered/H;

                    coverageSEM = sqrt( ...
                        coverageAll*(1-coverageAll)/H);

                    rows(end+1,:) = {
                        F(f).name,char(method), ...
                        N,R,H,d,char(indexNames(k)), ...
                        exact(d,k),mean(est), ...
                        mean(est-exact(d,k)), ...
                        nAvailable,nCovered, ...
                        nAvailable/H, ...
                        conditionalCoverage,coverageAll, ...
                        coverageSEM,meanWidth, ...
                        H*R*N*(D+2)
                    };

                end

            end

            record.name = F(f).name;

            record.method = char(method);

            record.N = N;

            record.seeds = allSeeds;

            record.exact = exact;

            record.indices = allIndices;

            record.estimates = estimates;

            record.lower = lower;

            record.upper = upper;

            record.available = available;

            record.covered = covered;

            record.widths = widths;

            record.elapsedSeconds = elapsed;

            raw{end+1,1} = record;

            fprintf('Available intervals: %.4f %%\n', ...
                100*mean(available,'all'));

            fprintf('Coverage across all cases: %.4f %%\n', ...
                100*mean(covered,'all'));

            fprintf('Elapsed: %.6f s\n',elapsed);

        end

    end

end

%% Result table

results = cell2table(rows,'VariableNames',{
    'Function','Method','N','Replicates', ...
    'Experiments','Parameter','IndexType', ...
    'Exact','MeanEstimate','Bias', ...
    'AvailableCount','CoveredCount', ...
    'Availability','CoverageConditional', ...
    'CoverageAll','CoverageSEM', ...
    'MeanWidth','Evaluations'
});

assert(all(results.Availability>=0));

assert(all(results.Availability<=1));

assert(all(results.CoverageAll>=0));

assert(all(results.CoverageAll<=1));

assert(all(results.CoveredCount<=results.AvailableCount));

defined = results.AvailableCount>0;

assert(all(results.MeanWidth(defined)>=0));

disp(results);

%% Export

writetable(results,fullfile(outDir, ...
    'sobol_coverage_results.csv'));

references = rmfield(F,'evaluate');

save(fullfile(outDir,'sobol_coverage_results.mat'), ...
    'results','references','methods','sizes', ...
    'R','H','alpha','raw','-v7.3');

fprintf('\nSOBOL EMPIRICAL COVERAGE STUDY COMPLETED\n');

fprintf(['Observed coverage is diagnostic and ', ...
    'is not forced to equal nominal coverage.\n']);

end
