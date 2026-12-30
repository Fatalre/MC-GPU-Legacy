function greenhouse_sobol_study_v120(refRoot,outDir)

C = greenhouse_sensitivity_context_v120(refRoot);

folder = fullfile(outDir,'sobol');

if ~isfolder(folder)
    mkdir(folder);
end

sizes = [256 512 1024 2048];

N = max(sizes);

seeds = 92001:92016;

R = numel(seeds);

D = C.D;

K = numel(sizes);

S = nan(D,C.Q,R,K);

ST = nan(D,C.Q,R,K);

energyMax = zeros(R,1);

fprintf('\n========== GREENHOUSE SOBOL STUDY ==========\n');

fprintf('Base sample size: %d\n',N);

fprintf('Replicates: %d\n',R);

fprintf('Parameter groups: %d\n',D);

fprintf('Total budget: %d\n',R*N*(D+2));

%% Independent randomized replicates

for r = 1:R

    seed = seeds(r);

    fprintf('\n========== REPLICATE %d/%d ==========\n',r,R);

    fprintf('Seed: %d\n',seed);

    [W,design] = mc_sobol_design(D,N,seed,'sobol');

    repDir = fullfile(folder,sprintf('seed_%d',seed));

    if ~isfolder(repDir)
        mkdir(repDir);
    end

    [Q,diagnostics,info,P,X] = ...
        greenhouse_sensitivity_run_v120( ...
        C,W,repDir,design);

    energyMax(r) = max(diagnostics.EnergyClosure);

    %% Nested block prefixes, without new model runs

    for k = 1:K

        n = sizes(k);

        rows = zeros(n*(D+2),1);

        for block = 0:D+1

            dst = block*n+(1:n);

            src = block*N+(1:n);

            rows(dst) = src;

        end

        Wn = W(rows,:);

        Qn = Q(rows,:);

        [Wcheck,designN] = ...
            mc_sobol_design(D,n,seed,'sobol');

        assert(isequal(Wn,Wcheck), ...
            'Nested Sobol block prefix mismatch.');

        S(:,:,r,k) = mc_sobol_first_order( ...
            Wn,Qn,designN);

        ST(:,:,r,k) = mc_sobol_total_order( ...
            Wn,Qn,designN);

    end

    %% Preserve full replicate evidence

    Sr = reshape(S(:,:,r,:),D,C.Q,K);

    STr = reshape(ST(:,:,r,:),D,C.Q,K);

    temporary = [tempname(repDir) '.mat'];

    save(temporary, ...
        'W','X','P','Q','design','diagnostics', ...
        'info','Sr','STr','sizes','seed','-v7.3');

    [ok,msg] = movefile(temporary, ...
        fullfile(repDir,'replicate_results.mat'),'f');

    assert(ok,msg);

end

%% Statistical uncertainty and convergence

reports = cell(K,1);

rows = {};

types = ["FirstOrder","TotalOrder","Interaction"];

halfWidthTolerance = 0.03;

changeTolerance = 0.03;

previous = nan(D*C.Q,3);

convergence = {};

for k = 1:K

    report = mc_sobol_replicate_uncertainty( ...
        S(:,:,:,k),ST(:,:,:,k),seeds,0.05);

    report.baseSampleSize = sizes(k);

    reports{k} = report;

    tables = {
        report.firstOrder
        report.totalOrder
        report.interaction
    };

    for t = 1:3

        T = tables{t};

        halfWidth = (T.CI_High-T.CI_Low)/2;

        change = abs(T.Estimate-previous(:,t));

        precisionPassed = ...
            T.IntervalAvailable & ...
            halfWidth<=halfWidthTolerance;

        changePassed = isfinite(change) & ...
            change<=changeTolerance;

        resolved = precisionPassed & changePassed;

        for j = 1:height(T)

            p = T.Parameter(j);

            q = T.Output(j);

            rows(end+1,:) = {
                sizes(k), ...
                C.spec.names{p}, ...
                C.spec.qoiNames{q}, ...
                char(types(t)), ...
                T.Estimate(j),T.SD(j),T.SEM(j), ...
                T.CI_Low(j),T.CI_High(j), ...
                T.ValidReplicates(j), ...
                T.IntervalAvailable(j), ...
                T.Degenerate(j), ...
                halfWidth(j),change(j), ...
                precisionPassed(j), ...
                changePassed(j),resolved(j)
            };

        end

        convergence(end+1,:) = {
            sizes(k),char(types(t)), ...
            height(T),nnz(T.IntervalAvailable), ...
            nnz(precisionPassed), ...
            nnz(changePassed),nnz(resolved)
        };

        previous(:,t) = T.Estimate;

    end

end

results = cell2table(rows,'VariableNames',{
    'N','Parameter','QoI','IndexType', ...
    'Estimate','SD','SEM','CI_Low','CI_High', ...
    'ValidReplicates','IntervalAvailable', ...
    'Degenerate','HalfWidth','DeltaEstimate', ...
    'PrecisionPassed','ChangePassed','Resolved'
});

convergence = cell2table(convergence,'VariableNames',{
    'N','IndexType','Indices','Available', ...
    'PrecisionPassed','ChangePassed','Resolved'
});

fprintf('\n========== SOBOL CONVERGENCE ==========\n');

disp(convergence);

%% Final ranking

fprintf('\n========== FINAL TOTAL-ORDER RANKING ==========\n');

for q = 1:C.Q

    T = results( ...
        results.N==N & ...
        string(results.IndexType)=="TotalOrder" & ...
        string(results.QoI)==C.spec.qoiNames{q} & ...
        isfinite(results.Estimate),:);

    T = sortrows(T,'Estimate','descend');

    fprintf('\n%s\n',C.spec.qoiNames{q});

    disp(T(1:min(5,height(T)),{
        'Parameter','Estimate','CI_Low','CI_High', ...
        'Resolved'}));

end

assert(all(energyMax<=1e-3));

fprintf('\nMaximum energy closure: %.12e\n', ...
    max(energyMax));

%% Export

writetable(results,fullfile(folder, ...
    'greenhouse_sobol_results.csv'));

writetable(convergence,fullfile(folder, ...
    'greenhouse_sobol_convergence.csv'));

final = results(results.N==N,:);

writetable(final,fullfile(folder, ...
    'greenhouse_sobol_final.csv'));

save(fullfile(folder,'greenhouse_sobol_results.mat'), ...
    'S','ST','sizes','seeds','reports','results', ...
    'convergence','energyMax', ...
    'halfWidthTolerance','changeTolerance','-v7.3');

fprintf('\nGREENHOUSE SOBOL STUDY COMPLETED\n');

end
