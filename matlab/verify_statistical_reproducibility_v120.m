function verify_statistical_reproducibility_v120( ...
    oldResults,stage8,R)

files = {
    fullfile(oldResults,'analytic', ...
        'sampling_analytic_results.mat')
    fullfile(R,'v110','analytic', ...
        'sampling_analytic_results.mat')

    fullfile(oldResults,'mean_coverage', ...
        'sampling_coverage.mat')
    fullfile(R,'v110','mean_coverage', ...
        'sampling_coverage.mat')

    fullfile(oldResults,'tail_coverage', ...
        'tail_coverage_results.mat')
    fullfile(R,'v110','tail_coverage', ...
        'tail_coverage_results.mat')

    fullfile(stage8, ...
        'sobol_analytical_results.mat')
    fullfile(R,'stage8', ...
        'sobol_analytical_results.mat')

    fullfile(stage8, ...
        'sobol_coverage_results.mat')
    fullfile(R,'stage8', ...
        'sobol_coverage_results.mat')
};

files = reshape(files,2,[]).';

count = 0;

for k = 1:size(files,1)

    fprintf('\n========== STUDY %d ==========\n',k);

    A = load(files{k,1});
    B = load(files{k,2});

    if k==1

        A = rmfield(A,'times');
        B = rmfield(B,'times');

        A.results.MedianTime_s = [];
        B.results.MedianTime_s = [];

    elseif k>=4

        assert(numel(A.raw)==numel(B.raw));

        for j = 1:numel(A.raw)

            A.raw{j} = rmfield( ...
                A.raw{j},'elapsedSeconds');

            B.raw{j} = rmfield( ...
                B.raw{j},'elapsedSeconds');

        end

    end

    assert(isequal( ...
        sort(fieldnames(A)), ...
        sort(fieldnames(B))));

    names = fieldnames(A);

    for j = 1:numel(names)

        name = names{j};

        assert(isequaln(A.(name),B.(name)), ...
            'Study %d mismatch: %s',k,name);

        count = count+1;

        fprintf('%s: IDENTICAL\n',name);

    end

end

fprintf('\nVerified top-level MAT fields: %d\n',count);

fprintf('\nALL STATISTICAL MAT RESULTS ARE IDENTICAL\n');

assert(count==65);

end
