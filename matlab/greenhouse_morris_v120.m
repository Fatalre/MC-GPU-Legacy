function greenhouse_morris_v120(refRoot,outDir)

C = greenhouse_sensitivity_context_v120(refRoot);

folder = fullfile(outDir,'morris');

if ~isfolder(folder)
    mkdir(folder);
end

R = 128;

levels = 6;

seed = 91001;

[W,design] = mc_morris_design( ...
    C.D,R,levels,seed);

fprintf('\n========== GREENHOUSE MORRIS ==========\n');

fprintf('Parameters: %d\n',C.D);

fprintf('Trajectories: %d\n',R);

fprintf('Grid levels: %d\n',levels);

fprintf('Evaluations: %d\n',size(W,1));

[Q,diagnostics,info,P,X] = ...
    greenhouse_sensitivity_run_v120( ...
    C,W,folder,design);

[stats,EE,meta] = mc_morris_effects(W,Q,design);

rows = {};

for q = 1:C.Q

    for j = 1:C.D

        rows(end+1,:) = {
            C.spec.names{j}, ...
            C.spec.qoiNames{q}, ...
            C.spec.qoiUnits{q}, ...
            stats.mu(j,q), ...
            stats.muStar(j,q), ...
            stats.sigma(j,q)
        };

    end

end

results = cell2table(rows,'VariableNames',{
    'Parameter','QoI','Unit','Mu','MuStar','Sigma'
});

%% Ranking for each output

fprintf('\n========== MORRIS RANKING ==========\n');

for q = 1:C.Q

    T = results( ...
        string(results.QoI)==C.spec.qoiNames{q},:);

    T = sortrows(T,'MuStar','descend');

    fprintf('\n%s\n',C.spec.qoiNames{q});

    disp(T(1:5,:));

end

fprintf('\nMaximum energy closure: %.12e\n', ...
    max(diagnostics.EnergyClosure));

writetable(results,fullfile(folder, ...
    'greenhouse_morris_results.csv'));

save(fullfile(folder,'greenhouse_morris_results.mat'), ...
    'W','X','P','Q','design','stats','EE','meta', ...
    'results','diagnostics','info','-v7.3');

fprintf('\nGREENHOUSE MORRIS COMPLETED\n');

end
