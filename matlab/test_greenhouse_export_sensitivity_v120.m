function test_greenhouse_export_sensitivity_v120( ...
    stage8,stage9,outDir)

report = greenhouse_export_sensitivity_v120( ...
    stage8,stage9,outDir);

fprintf('\n========== REPORT VERIFICATION ==========\n');

%% Figure verification

extensions = [".pdf",".png",".fig"];

assert(numel(report.figures)==17);

for k = 1:numel(report.figures)

    stem = report.figures(k);

    for ext = extensions

        path = fullfile(outDir,stem+ext);

        assert(isfile(path));

        info = dir(path);

        assert(info.bytes>0);

    end

    info = imfinfo(fullfile(outDir,stem+".png"));

    assert(info.Width>=2000);
    assert(info.Height>=1000);

    fig = openfig(fullfile(outDir,stem+".fig"), ...
        'invisible');

    assert(isgraphics(fig,'figure'));

    close(fig);

    fprintf('%s: PASS\n',stem);

end

%% Numerical regression

A = load(fullfile(stage9, ...
    'greenhouse_screening.mat'),'results');

B = load(fullfile(stage9, ...
    'morris','greenhouse_morris_results.mat'), ...
    'results');

C = load(fullfile(stage9, ...
    'sobol','greenhouse_sobol_results.mat'), ...
    'results','convergence');

assert(isequaln(report.screening,A.results));

assert(isequaln(report.morris,B.results));

assert(isequaln(report.sobol,C.results));

assert(isequaln(report.convergence,C.convergence));

T = C.results(C.results.N==2048,:);

assert(isequaln(report.finalSobol,T));

fprintf('Original numerical tables: IDENTICAL\n');

%% Saved report

R = load(fullfile(outDir, ...
    'sensitivity_report.mat'),'report');

assert(isequaln(R.report,report));

fprintf('Structured MAT report: IDENTICAL\n');

assert(report.conditionalUQ);

assert(~report.independentExperimentalValidation);

assert(report.confidenceLevel==0.95);

fprintf('Scientific scope metadata: PASS\n');

fprintf('Verified PDF/PNG/FIG files: %d\n', ...
    numel(report.figures)*3);

fprintf('\nALL SCIENTIFIC GSA EXPORT TESTS PASSED\n');

end
