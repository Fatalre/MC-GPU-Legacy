function test_mc_export_uncertainty_v110(outDir)

N = 1024;

R = 16;

spec = repmat( ...
    struct('name','Uniform', ...
    'distribution','uniform', ...
    'lower',0,'upper',1,'parameters',[]),1,3);

methods = ["MC","LHS","Sobol"];

for mi = 1:numel(methods)

    method = methods(mi);

    Y = zeros(N,2,R);

    for r = 1:R

        seed = 71001+r;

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

        Y = reshape(permute(Y,[1 3 2]),N*R,2);

    end

    folder = fullfile(outDir,char(method));

    report = mc_export_uncertainty( ...
        Y,method, ...
        [0.025 0.5 0.975], ...
        [1.4 0.999], ...
        folder, ...
        ["Sum","Uniform"], ...
        ["1","1"], ...
        0.05);

    assert(height(report.mean)==2);

    assert(height(report.quantiles)==6);

    assert(height(report.exceedance)==2);

    assert(report.totalEvaluations==N*R);

    files = [
        "mean_uncertainty.csv"
        "quantile_uncertainty.csv"
        "exceedance_uncertainty.csv"
        "uncertainty_report.mat"
        "qoi_01.pdf"
        "qoi_01.png"
        "qoi_01.fig"
        "qoi_02.pdf"
        "qoi_02.png"
        "qoi_02.fig"
    ];

    for k = 1:numel(files)

        path = fullfile(folder,files(k));

        assert(isfile(path));

        info = dir(path);

        assert(info.bytes>0);

    end

    A = load(fullfile(folder, ...
        'uncertainty_report.mat'));

    assert(isequaln(A.report,report));

    fprintf('%s report verification: PASS\n',method);

end

fprintf('\nALL REPORT EXPORT TESTS PASSED\n');

end
