function verify_sobol_analytical_v120(outDir)

if ~isfolder(outDir)
    mkdir(outDir);
end

F = mc_sobol_benchmark_functions;

methods = ["mc","sobol"];

sizes = [256 1024 4096 16384];

R = 32;

seeds = 81001:81032;

indexNames = ["FirstOrder","TotalOrder","Interaction"];

results = {};

raw = {};

exactRows = {};

fprintf('\n========== ANALYTICAL SOBOL VERIFICATION ==========\n');

%% Analytical reference tables

for f = 1:numel(F)

    D = F(f).D;

    exact = [
        F(f).firstOrder, ...
        F(f).totalOrder, ...
        F(f).interaction
    ];

    fprintf('\n========== %s ==========\n',F(f).name);

    disp(array2table(exact, ...
        'VariableNames',cellstr(indexNames)));

    for d = 1:D

        exactRows(end+1,:) = {
            F(f).name,d, ...
            exact(d,1),exact(d,2),exact(d,3)
        };

    end

end

%% Equal-budget convergence study

for f = 1:numel(F)

    D = F(f).D;

    exact = [
        F(f).firstOrder, ...
        F(f).totalOrder, ...
        F(f).interaction
    ];

    for method = methods

        for N = sizes

            fprintf('\n%s | %s | N=%d | R=%d\n', ...
                F(f).name,method,N,R);

            Z = zeros(D,3,R);

            timer = tic;

            for r = 1:R

                [U,M] = mc_sobol_design( ...
                    D,N,seeds(r),method);

                Y = F(f).evaluate(U);

                S = mc_sobol_first_order(U,Y,M);

                ST = mc_sobol_total_order(U,Y,M);

                Z(:,:,r) = [S,ST,ST-S];

            end

            elapsed = toc(timer);

            assert(all(isfinite(Z),'all'));

            E = Z-exact;

            estimate = mean(Z,3);

            bias = mean(E,3);

            rmse = sqrt(mean(E.^2,3));

            maxError = max(abs(E),[],3);

            sd = std(Z,0,3);

            for d = 1:D

                for k = 1:3

                    results(end+1,:) = {
                        F(f).name,char(method), ...
                        N,R,D,d,char(indexNames(k)), ...
                        exact(d,k),estimate(d,k), ...
                        bias(d,k),rmse(d,k), ...
                        maxError(d,k),sd(d,k), ...
                        R*N*(D+2)
                    };

                end

            end

            record.name = F(f).name;

            record.method = char(method);

            record.N = N;

            record.seeds = seeds;

            record.estimates = Z;

            record.exact = exact;

            record.elapsedSeconds = elapsed;

            raw{end+1,1} = record;

            fprintf('Max absolute bias: %.12e\n', ...
                max(abs(bias),[],'all'));

            fprintf('Max RMSE: %.12e\n', ...
                max(rmse,[],'all'));

            fprintf('Elapsed: %.6f s\n',elapsed);

        end

    end

end

%% Result tables

results = cell2table(results,'VariableNames',{
    'Function','Method','N','Replicates', ...
    'Dimension','Parameter','IndexType', ...
    'Exact','Estimate','Bias','RMSE', ...
    'MaxError','SD','Evaluations'
});

exactTable = cell2table(exactRows,'VariableNames',{
    'Function','Parameter', ...
    'FirstOrder','TotalOrder','Interaction'
});

%% Aggregate convergence diagnostics

rows = {};

for f = 1:numel(F)

    for method = methods

        for N = sizes

            for type = indexNames

                mask = ...
                    string(results.Function)==F(f).name & ...
                    string(results.Method)==method & ...
                    results.N==N & ...
                    string(results.IndexType)==type;

                T = results(mask,:);

                rows(end+1,:) = {
                    F(f).name,char(method),N,char(type), ...
                    max(abs(T.Bias)), ...
                    sqrt(mean(T.RMSE.^2)), ...
                    max(T.RMSE)
                };

            end

        end

    end

end

summary = cell2table(rows,'VariableNames',{
    'Function','Method','N','IndexType', ...
    'MaxAbsBias','AggregateRMSE','MaxRMSE'
});

disp(summary);

%% Prespecified large-budget acceptance

final = summary(summary.N==max(sizes),:);

biasTolerance = 0.025;

rmseTolerance = 0.06;

assert(all(final.MaxAbsBias<=biasTolerance), ...
    'Large-budget analytical bias criterion failed.');

assert(all(final.MaxRMSE<=rmseTolerance), ...
    'Large-budget analytical RMSE criterion failed.');

%% Export numerical evidence

writetable(exactTable,fullfile(outDir, ...
    'sobol_exact_indices.csv'));

writetable(results,fullfile(outDir, ...
    'sobol_analytical_results.csv'));

writetable(summary,fullfile(outDir, ...
    'sobol_convergence_summary.csv'));

% Save reference definitions without function handles.

references = rmfield(F,'evaluate');

save(fullfile(outDir,'sobol_analytical_results.mat'), ...
    'results','summary','exactTable','references', ...
    'methods','sizes','R','seeds','raw', ...
    'biasTolerance','rmseTolerance','-v7.3');

fprintf('\nALL ANALYTICAL SOBOL BENCHMARKS PASSED\n');

end
