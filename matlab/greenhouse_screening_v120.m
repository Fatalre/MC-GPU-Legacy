function greenhouse_screening_v120(refRoot,outDir)

C = greenhouse_sensitivity_context_v120(refRoot);

seeds = [31001 31002 31003];

Xall = [];
Yall = [];

raw = {};

rows = {};

fprintf('\n========== GREENHOUSE SCREENING ==========\n');

for seed = [seeds 0]

    if seed~=0

        base = fullfile(refRoot, ...
            'mc_candidate17_v10', ...
            sprintf('seed_%d',seed));

        A = load(fullfile(base,'inputs.mat'), ...
            'random01','P','Qinputs');

        B = load(fullfile(base,'mc_results.mat'), ...
            'P','Q','energyClosure','finite');

        [P,X] = greenhouse_sensitivity_parameters_v120( ...
            A.random01,C);

        assert(isequal(P,A.P));
        assert(isequal(P,B.P));
        assert(isequal(X,A.Qinputs));

        assert(all(B.finite));

        assert(all(isfinite(B.Q),'all'));

        assert(all(isfinite(B.energyClosure)));

        assert(all(B.energyClosure>=0 & ...
            B.energyClosure<=1e-3));

        Y = B.Q;

        Xall = [Xall;X];

        Yall = [Yall;Y];

    else

        X = Xall;

        Y = Yall;

        assert(size(X,1)==30000);

    end

    fprintf('\nSeed: %d | N=%d\n',seed,size(X,1));

    [RP,MP] = mc_sensitivity_pearson(X,Y);

    [RS,MS] = mc_sensitivity_spearman(X,Y);

    [RR,MR] = mc_sensitivity_prcc(X,Y);

    assert(isequal(size(RP),[11 8]));

    assert(isequal(size(RS),[11 8]));

    assert(isequal(size(RR),[11 8]));

    coefficients = cat(3,RP,RS,RR);

    methodNames = [
        "Pearson","Spearman","PRCC"
    ];

    for k = 1:3

        for q = 1:C.Q

            for j = 1:C.D

                value = coefficients(j,q,k);

                rows(end+1,:) = {
                    seed,size(X,1), ...
                    C.spec.names{j}, ...
                    C.spec.qoiNames{q}, ...
                    char(methodNames(k)), ...
                    value,abs(value),isfinite(value)
                };

            end

        end

    end

    raw{end+1,1} = struct( ...
        'seed',seed, ...
        'N',size(X,1), ...
        'pearson',RP, ...
        'spearman',RS, ...
        'prcc',RR, ...
        'pearsonMeta',MP, ...
        'spearmanMeta',MS, ...
        'prccMeta',MR);

end

results = cell2table(rows,'VariableNames',{
    'Seed','N','Parameter','QoI','Method', ...
    'Coefficient','AbsoluteCoefficient','Defined'
});

%% Display pooled top three coefficients

fprintf('\n========== TOP THREE PER QOI ==========\n');

for method = ["Pearson","Spearman","PRCC"]

    fprintf('\n========== %s ==========\n',method);

    for q = 1:C.Q

        subset = results( ...
            results.Seed==0 & ...
            string(results.QoI)==C.spec.qoiNames{q} & ...
            string(results.Method)==method & ...
            results.Defined,:);

        subset = sortrows(subset, ...
            'AbsoluteCoefficient','descend');

        fprintf('\n%s\n',C.spec.qoiNames{q});

        disp(subset(1:min(3,height(subset)), ...
            {'Parameter','Coefficient'}));

    end

end

%% Variation across seeds

RP = cat(3,raw{1}.pearson, ...
    raw{2}.pearson,raw{3}.pearson);

RS = cat(3,raw{1}.spearman, ...
    raw{2}.spearman,raw{3}.spearman);

RR = cat(3,raw{1}.prcc, ...
    raw{2}.prcc,raw{3}.prcc);

V = [
    max(RP,[],3)-min(RP,[],3), ...
    max(RS,[],3)-min(RS,[],3), ...
    max(RR,[],3)-min(RR,[],3)
];

fprintf('\nMaximum across-seed coefficient range: %.12e\n', ...
    max(V,[],'all'));

%% Preserve evidence

writetable(results,fullfile(outDir, ...
    'greenhouse_screening.csv'));

save(fullfile(outDir,'greenhouse_screening.mat'), ...
    'results','raw','Xall','Yall','seeds','-v7.3');

fprintf('\nGREENHOUSE SCREENING COMPLETED\n');

end
