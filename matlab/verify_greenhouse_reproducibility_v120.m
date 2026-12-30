function verify_greenhouse_reproducibility_v120( ...
    original,repeated)

fprintf('\n========== GREENHOUSE REPRODUCIBILITY ==========\n');

files = {
    'greenhouse_screening.mat'
    'morris/greenhouse_morris_results.mat'
    'sobol/greenhouse_sobol_results.mat'
};

seeds = 92001:92016;

for seed = seeds

    files{end+1,1} = sprintf( ...
        'sobol/seed_%d/replicate_results.mat',seed);

end

fieldCount = 0;

morrisCount = 0;
sobolCount = 0;

newBlocks = 0;
recoveredBlocks = 0;

maxQoIError = 0;
maxEnergyError = 0;
maxEnergyClosure = 0;

for k = 1:numel(files)

    fprintf('\n========== %s ==========\n',files{k});

    A = load(fullfile(original,files{k}));

    B = load(fullfile(repeated,files{k}));

    assert(isequal( ...
        sort(fieldnames(A)), ...
        sort(fieldnames(B))));

    %% Execution diagnostics

    if isfield(B,'info')

        assert(B.info.resumedBlocks==0);

        if contains(files{k},'morris')

            assert(B.info.newBlocks==1);

            morrisCount = morrisCount+size(B.Q,1);

        else

            assert(B.info.newBlocks==14);

            sobolCount = sobolCount+size(B.Q,1);

        end

        newBlocks = newBlocks+B.info.newBlocks;

        recoveredBlocks = recoveredBlocks+ ...
            B.info.resumedBlocks;

        assert(all(B.diagnostics.Finite));

        qError = max(abs(A.Q-B.Q),[],'all');

        energyError = max(abs( ...
            A.diagnostics.EnergyClosure- ...
            B.diagnostics.EnergyClosure));

        maxQoIError = max(maxQoIError,qError);

        maxEnergyError = max(maxEnergyError,energyError);

        maxEnergyClosure = max(maxEnergyClosure, ...
            max(B.diagnostics.EnergyClosure));

        fprintf('QoI difference: %.12e\n',qError);

        fprintf('Energy difference: %.12e\n',energyError);

        % Workflow-specific metadata and timings
        % are excluded from numerical equality.

        A = rmfield(A,'info');

        B = rmfield(B,'info');

    end

    %% Exact field comparison

    names = fieldnames(A);

    for j = 1:numel(names)

        name = names{j};

        assert(isequaln(A.(name),B.(name)), ...
            'Numerical mismatch: %s / %s', ...
            files{k},name);

        fprintf('%s: IDENTICAL\n',name);

        fieldCount = fieldCount+1;

    end

end

%% Final acceptance

assert(morrisCount==1536);

assert(sobolCount==425984);

assert(newBlocks==225);

assert(recoveredBlocks==0);

assert(maxQoIError==0);

assert(maxEnergyError==0);

assert(maxEnergyClosure<=1e-3);

F = load(fullfile(repeated,'sobol', ...
    'greenhouse_sobol_results.mat'),'results');

final = F.results(F.results.N==2048,:);

assert(height(final)==264);

assert(all(final.Resolved));

fprintf('\n========== FINAL NUMERICAL SUMMARY ==========\n');

fprintf('Compared MAT files: %d\n',numel(files));

fprintf('Compared numerical fields: %d\n',fieldCount);

fprintf('Morris evaluations: %d\n',morrisCount);

fprintf('Sobol evaluations: %d\n',sobolCount);

fprintf('New blocks: %d\n',newBlocks);

fprintf('Recovered blocks: %d\n',recoveredBlocks);

fprintf('Maximum QoI difference: %.12e\n',maxQoIError);

fprintf('Maximum energy difference: %.12e\n',maxEnergyError);

fprintf('Maximum energy closure: %.12e\n',maxEnergyClosure);

fprintf('Resolved indices: %d / %d\n', ...
    nnz(final.Resolved),height(final));

fprintf('\nALL GREENHOUSE NUMERICAL RESULTS ARE IDENTICAL\n');

assert(fieldCount==185);
assert(numel(files)==19);

end
