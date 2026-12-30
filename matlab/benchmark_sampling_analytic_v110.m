function benchmark_sampling_analytic_v110(outDir)

if nargin<1
    outDir = fullfile(pwd,'..','results');
end

if ~isfolder(outDir)
    mkdir(outDir);
end

sizes = [256 1024 4096 16384];

replicates = 32;

seeds = 41001+(0:replicates-1);

methods = ["MC","LHS","Sobol"];

functions = [
    "Additive"
    "Interaction"
    "Exponential"
    "Discontinuous"
    "CorrelatedNormal"
];

exact = [
    3
    1/8
    (exp(1)-1)^3
    0.5
    0.7
];

uniformSpec = repmat( ...
    struct('name','Uniform', ...
    'distribution','uniform', ...
    'lower',0,'upper',1,'parameters',[]),1,6);

normalSpec = repmat( ...
    struct('name','Normal', ...
    'distribution','normal', ...
    'lower',-Inf,'upper',Inf, ...
    'parameters',[0 1]),1,2);

R = [1 0.7;0.7 1];

nMethods = numel(methods);
nSizes = numel(sizes);
nFunctions = numel(functions);

estimates = nan( ...
    nMethods,nSizes,replicates,nFunctions);

times = nan(nMethods,nSizes,replicates);

rows = {};

fprintf('\n========== ANALYTICAL SAMPLING BENCHMARK ==========\n');

fprintf('Replicates: %d\n',replicates);
fprintf('Analytical functions: %d\n',nFunctions);

globalRNG = rng;

for ni = 1:nSizes

    N = sizes(ni);

    fprintf('\n========== N = %d ==========\n',N);

    for mi = 1:nMethods

        method = methods(mi);

        fprintf('\nMethod: %s\n',method);

        for ri = 1:replicates

            seed = seeds(ri);

            timer = tic;

            switch method

                case "MC"

                    U = mc_sample( ...
                        uniformSpec,N,seed);

                case "LHS"

                    U = mc_sample_lhs( ...
                        uniformSpec,N,seed);

                case "Sobol"

                    U = mc_sample_sobol( ...
                        uniformSpec,N,seed);

            end

            assert(isequal(size(U),[N,6]));

            %% Analytical test functions

            Q = zeros(N,nFunctions);

            % Additive model

            Q(:,1) = sum(U,2);

            % Parameter interactions

            Q(:,2) = prod(U(:,1:3),2);

            % Smooth nonlinear function

            Q(:,3) = exp(sum(U(:,1:3),2));

            % Discontinuous threshold indicator

            Q(:,4) = double( ...
                U(:,1)+U(:,2)>1);

            % Correlated standard normal product

            X = mc_transform_samples( ...
                U(:,1:2),normalSpec,R);

            Q(:,5) = X(:,1).*X(:,2);

            assert(all(isfinite(Q),'all'));

            estimates(mi,ni,ri,:) = ...
                reshape(mean(Q,1),1,1,1,[]);

            times(mi,ni,ri) = toc(timer);

        end

        E = reshape( ...
            estimates(mi,ni,:,:), ...
            replicates,nFunctions);

        for fi = 1:nFunctions

            err = E(:,fi)-exact(fi);

            empiricalBias = mean(err);

            empiricalRMSE = sqrt(mean(err.^2));

            meanAbsError = mean(abs(err));

            maxAbsError = max(abs(err));

            rows(end+1,:) = {
                char(method), ...
                N, ...
                char(functions(fi)), ...
                exact(fi), ...
                mean(E(:,fi)), ...
                empiricalBias, ...
                empiricalRMSE, ...
                meanAbsError, ...
                maxAbsError, ...
                median(times(mi,ni,:),'all')
            };

            fprintf('%-20s RMSE = %.8e\n', ...
                functions(fi),empiricalRMSE);

        end

    end

end

assert(isequal(globalRNG,rng));

%% Main results

results = cell2table(rows,'VariableNames',{
    'Method'
    'N'
    'Function'
    'ExactMean'
    'EstimatedMean'
    'Bias'
    'RMSE'
    'MAE'
    'MaxError'
    'MedianTime_s'
}.');

%% Absolute numerical acceptance

% Verify all methods at largest sample size.
% Do not require one method to outperform another.

tolerance = [
    0.01
    0.01
    0.05
    0.01
    0.02
];

for mi = 1:nMethods

    E = reshape( ...
        estimates(mi,end,:,:), ...
        replicates,nFunctions);

    bias = abs(mean(E,1).'-exact);

    assert(all(bias<=tolerance), ...
        'Analytical acceptance failed for %s.', ...
        methods(mi));

end

%% Equal-budget efficiency comparison

comparisonRows = {};

for ni = 1:nSizes

    N = sizes(ni);

    for fi = 1:nFunctions

        mask = results.N==N & ...
            string(results.Function)==functions(fi);

        T = results(mask,:);

        rmseMC = T.RMSE( ...
            string(T.Method)=="MC");

        rmseLHS = T.RMSE( ...
            string(T.Method)=="LHS");

        rmseSobol = T.RMSE( ...
            string(T.Method)=="Sobol");

        comparisonRows(end+1,:) = {
            N,char(functions(fi)), ...
            rmseMC,rmseLHS,rmseSobol, ...
            rmseMC/rmseLHS, ...
            rmseMC/rmseSobol
        };

    end

end

comparison = cell2table( ...
    comparisonRows,'VariableNames',{
    'N'
    'Function'
    'MC_RMSE'
    'LHS_RMSE'
    'Sobol_RMSE'
    'MC_to_LHS_ErrorRatio'
    'MC_to_Sobol_ErrorRatio'
}.');

fprintf('\n========== EQUAL-BUDGET COMPARISON ==========\n');

disp(comparison);

%% Save evidence

writetable(results,fullfile(outDir, ...
    'sampling_analytic_results.csv'));

writetable(comparison,fullfile(outDir, ...
    'sampling_analytic_comparison.csv'));

save(fullfile(outDir, ...
    'sampling_analytic_results.mat'), ...
    'results','comparison','estimates', ...
    'times','methods','sizes','seeds', ...
    'replicates','functions','exact', ...
    'tolerance','uniformSpec','normalSpec','R', ...
    '-v7.3');

fprintf('\nGLOBAL RNG ISOLATION: PASS\n');

fprintf('ALL ANALYTICAL SAMPLING TESTS PASSED\n');

end
