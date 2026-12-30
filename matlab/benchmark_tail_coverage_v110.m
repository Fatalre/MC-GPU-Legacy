function benchmark_tail_coverage_v110(outDir)

if ~isfolder(outDir)
    mkdir(outDir);
end

methods = ["MC","LHS","Sobol"];

sizes = [256 1024];

groups = 64;

R = 16;

alpha = 0.05;

probabilities = [0.025 0.5 0.975];

thresholds = [1.4 0.999];

spec = repmat( ...
    struct('name','Uniform', ...
    'distribution','uniform', ...
    'lower',0,'upper',1,'parameters',[]),1,3);

%% Known analytical values

qSum = [
    sqrt(2*0.025)
    1
    2-sqrt(2*0.025)
];

qUniform = probabilities(:);

exact = [
    qSum
    qUniform
    0.18
    0.001
];

names = [
    "Sum_Q025"
    "Sum_Q500"
    "Sum_Q975"
    "Uniform_Q025"
    "Uniform_Q500"
    "Uniform_Q975"
    "Sum_Exceedance"
    "Rare_Exceedance"
];

K = numel(exact);

dimensions = [3,numel(sizes),groups,K];

estimates = nan(dimensions);

lower = nan(dimensions);

upper = nan(dimensions);

available = false(dimensions);

covered = false(dimensions);

approxAvailable = false(dimensions);

approxCovered = false(dimensions);

approxWidths = nan(dimensions);

rngBefore = rng;

fprintf('\n========== TAIL COVERAGE BENCHMARK ==========\n');

fprintf('Independent experiments: %d\n',groups);

fprintf('Replicates: %d\n',R);

fprintf('Nominal confidence: %.1f %%\n', ...
    100*(1-alpha));

%% Experimental coverage study

for ni = 1:numel(sizes)

    N = sizes(ni);

    fprintf('\n========== N = %d ==========\n',N);

    fprintf('Total budget: %d\n',N*R);

    for mi = 1:numel(methods)

        method = methods(mi);

        fprintf('\nMethod: %s\n',method);

        for g = 1:groups

            Y = zeros(N,2,R);

            for r = 1:R

                seed = 61000+ ...
                    (ni-1)*groups*R+ ...
                    (g-1)*R+r;

                switch method

                    case "MC"

                        U = mc_sample(spec,N,seed);

                    case "LHS"

                        U = mc_sample_lhs(spec,N,seed);

                    case "Sobol"

                        U = mc_sample_sobol(spec,N,seed);

                end

                Y(:,1,r) = U(:,1)+U(:,2);

                Y(:,2,r) = U(:,3);

            end

            if method=="MC"

                pooled = reshape( ...
                    permute(Y,[1 3 2]),N*R,2);

                S = mc_tail_uncertainty( ...
                    pooled,probabilities, ...
                    thresholds,'iid',alpha);

            else

                S = mc_tail_uncertainty( ...
                    Y,probabilities, ...
                    thresholds,'replicates',alpha);

            end

            E = [
                S.quantiles.Estimate
                S.exceedance.Estimate
            ];

            L = [
                S.quantiles.CI_Low
                S.exceedance.CI_Low
            ];

            H = [
                S.quantiles.CI_High
                S.exceedance.CI_High
            ];

            A = [
                S.quantiles.IntervalAvailable
                S.exceedance.IntervalAvailable
            ];

            assert(all(isfinite(E)));

            assert(all(L(A)<=H(A)));

            C = A & L<=exact & H>=exact;

            AL = [
                S.quantiles.ApproxCI_Low
                S.exceedance.ApproxCI_Low
            ];

            AH = [
                S.quantiles.ApproxCI_High
                S.exceedance.ApproxCI_High
            ];

            AA = [
                S.quantiles.ApproxIntervalAvailable
                S.exceedance.ApproxIntervalAvailable
            ];

            AC = AA & AL<=exact & AH>=exact;

            approxAvailable(mi,ni,g,:) = ...
                reshape(AA,1,1,1,K);

            approxCovered(mi,ni,g,:) = ...
                reshape(AC,1,1,1,K);

            approxWidths(mi,ni,g,:) = ...
                reshape(AH-AL,1,1,1,K);

            estimates(mi,ni,g,:) = ...
                reshape(E,1,1,1,K);

            lower(mi,ni,g,:) = ...
                reshape(L,1,1,1,K);

            upper(mi,ni,g,:) = ...
                reshape(H,1,1,1,K);

            available(mi,ni,g,:) = ...
                reshape(A,1,1,1,K);

            covered(mi,ni,g,:) = ...
                reshape(C,1,1,1,K);

        end

        fprintf('Experiments completed: %d/%d\n', ...
            groups,groups);

    end

end

assert(isequal(rngBefore,rng));

%% Summarize results

rows = {};

for ni = 1:numel(sizes)

    for mi = 1:numel(methods)

        for k = 1:K

            E = reshape( ...
                estimates(mi,ni,:,k),[],1);

            L = reshape( ...
                lower(mi,ni,:,k),[],1);

            H = reshape( ...
                upper(mi,ni,:,k),[],1);

            A = reshape( ...
                available(mi,ni,:,k),[],1);

            C = reshape( ...
                covered(mi,ni,:,k),[],1);

            nAvailable = sum(A);

            nCovered = sum(C);

            overallCoverage = nCovered/groups;

            if nAvailable>0

                conditionalCoverage = ...
                    nCovered/nAvailable;

                meanWidth = mean(H(A)-L(A));

            else

                conditionalCoverage = NaN;

                meanWidth = NaN;

            end

            AA = reshape( ...
                approxAvailable(mi,ni,:,k),[],1);

            AC = reshape( ...
                approxCovered(mi,ni,:,k),[],1);

            AW = reshape( ...
                approxWidths(mi,ni,:,k),[],1);

            nApprox = sum(AA);

            if nApprox>0

                approxCoverage = sum(AC)/nApprox;

                approxMeanWidth = mean(AW(AA));

            else

                approxCoverage = NaN;

                approxMeanWidth = NaN;

            end

            bias = mean(E-exact(k));

            rmse = sqrt(mean((E-exact(k)).^2));

            rows(end+1,:) = {
                char(methods(mi))
                sizes(ni)
                sizes(ni)*R
                char(names(k))
                exact(k)
                mean(E)
                bias
                rmse
                groups
                nAvailable
                nCovered
                overallCoverage
                conditionalCoverage
                meanWidth
                nApprox
                approxCoverage
                approxMeanWidth
            }.';

        end

    end

end

results = cell2table(rows,'VariableNames',{
    'Method'
    'N_PerReplicate'
    'TotalBudget'
    'Quantity'
    'TrueValue'
    'MeanEstimate'
    'Bias'
    'RMSE'
    'Experiments'
    'AvailableIntervals'
    'CoveredIntervals'
    'CoverageAll'
    'CoverageAvailable'
    'MeanIntervalWidth'
    'ApproxAvailable'
    'ApproxCoverage'
    'ApproxMeanWidth'
}.');

%% Display results

fprintf('\n========== QUANTILE COVERAGE ==========\n');

isQuantile = contains(string(results.Quantity),"_Q");

disp(results(isQuantile,:));

fprintf('\n========== EXCEEDANCE COVERAGE ==========\n');

disp(results(~isQuantile,:));

%% Save complete evidence

writetable(results,fullfile(outDir, ...
    'tail_coverage_results.csv'));

save(fullfile(outDir,'tail_coverage_results.mat'), ...
    'results','estimates','lower','upper', ...
    'available','covered','probabilities', ...
    'thresholds','names','exact','methods', ...
    'groups','R','sizes','alpha','spec', ...
    'approxAvailable','approxCovered','approxWidths', ...
    '-v7.3');

fprintf('\nGLOBAL RNG ISOLATION: PASS\n');

fprintf('TAIL COVERAGE DIAGNOSTIC COMPLETED\n');

end
