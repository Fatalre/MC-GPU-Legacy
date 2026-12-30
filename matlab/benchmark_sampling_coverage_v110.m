function benchmark_sampling_coverage_v110(outDir)

if ~isfolder(outDir)
    mkdir(outDir);
end

groups = 128;

R = 16;

N = 256;

alpha = 0.05;

methods = ["MC","LHS","Sobol"];

functions = ["Interaction","Exponential"];

exact = [1/8,(exp(1)-1)^3];

spec = repmat( ...
    struct('name','Uniform', ...
    'distribution','uniform', ...
    'lower',0,'upper',1,'parameters',[]),1,3);

coverage = false(3,groups,2);

widths = zeros(3,groups,2);

errors = zeros(3,groups,2);

degenerate = false(3,groups,2);

outerEstimates = zeros(3,groups,2);

rngBefore = rng;

fprintf('\n========== CONFIDENCE INTERVAL COVERAGE ==========\n');

fprintf('Independent experiments: %d\n',groups);
fprintf('Replicates: %d\n',R);
fprintf('Samples per replicate: %d\n',N);
fprintf('Total model evaluations per experiment: %d\n',N*R);

for mi = 1:numel(methods)

    method = methods(mi);

    fprintf('\n========== %s ==========\n',method);

    for g = 1:groups

        replicateMeans = zeros(R,2);

        raw = zeros(N*R,2);

        for r = 1:R

            seed = 51000+(g-1)*R+r;

            switch method

                case "MC"

                    U = mc_sample(spec,N,seed);

                case "LHS"

                    U = mc_sample_lhs(spec,N,seed);

                case "Sobol"

                    U = mc_sample_sobol(spec,N,seed);

            end

            Q = [
                prod(U,2), ...
                exp(sum(U,2))
            ];

            replicateMeans(r,:) = mean(Q,1);

            idx = (r-1)*N+(1:N);

            raw(idx,:) = Q;

        end

        if method=="MC"

            S = mc_mean_uncertainty( ...
                raw,'iid',alpha);

        else

            S = mc_mean_uncertainty( ...
                replicateMeans,'replicates',alpha);

        end

        coverage(mi,g,:) = reshape( ...
            S.lower<=exact & S.upper>=exact, ...
            1,1,2);

        widths(mi,g,:) = reshape( ...
            S.upper-S.lower,1,1,2);

        errors(mi,g,:) = reshape( ...
            S.estimate-exact,1,1,2);

        outerEstimates(mi,g,:) = reshape( ...
            S.estimate,1,1,2);

        degenerate(mi,g,:) = reshape( ...
            S.degenerateVariance,1,1,2);

    end

end

assert(isequal(rngBefore,rng));

assert(all(isfinite(widths),'all'));

assert(all(widths>=0,'all'));

%% Results

rows = {};

for mi = 1:numel(methods)

    for fi = 1:2

        hits = sum(coverage(mi,:,fi));

        observedCoverage = hits/groups;

        meanWidth = mean(widths(mi,:,fi));

        rmse = sqrt(mean(errors(mi,:,fi).^2));

        zeroVariance = sum(degenerate(mi,:,fi));

        rows(end+1,:) = {
            char(methods(mi)), ...
            char(functions(fi)), ...
            groups, ...
            hits, ...
            observedCoverage, ...
            meanWidth, ...
            rmse, ...
            zeroVariance
        };

    end

end

results = cell2table(rows,'VariableNames',{
    'Method'
    'Function'
    'Experiments'
    'Covered'
    'ObservedCoverage'
    'MeanIntervalWidth'
    'RMSE'
    'DegenerateIntervals'
}.');

disp(results);

writetable(results,fullfile(outDir, ...
    'sampling_coverage.csv'));

save(fullfile(outDir,'sampling_coverage.mat'), ...
    'results','coverage','widths','errors', ...
    'outerEstimates','degenerate', ...
    'functions','methods','exact', ...
    'groups','R','N','alpha','spec', ...
    '-v7.3');

fprintf('\nCOVERAGE DIAGNOSTIC COMPLETED\n');

fprintf('Nominal coverage: %.1f %%\n',100*(1-alpha));

end
