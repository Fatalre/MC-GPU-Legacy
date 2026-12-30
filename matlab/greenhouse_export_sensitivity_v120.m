function report = greenhouse_export_sensitivity_v120( ...
    stage8,stage9,outDir)

assert(~isfolder(outDir), ...
    'Output directory already exists.');

mkdir(outDir);

fprintf('\n========== SCIENTIFIC GSA EXPORT ==========\n');

%% Load verified numerical results

A = load(fullfile(stage9, ...
    'greenhouse_screening.mat'),'results');

B = load(fullfile(stage9, ...
    'morris','greenhouse_morris_results.mat'), ...
    'results');

C = load(fullfile(stage9, ...
    'sobol','greenhouse_sobol_results.mat'), ...
    'results','convergence','sizes','seeds', ...
    'halfWidthTolerance','changeTolerance');

screening = A.results;
morris = B.results;
sobol = C.results;

finalN = max(C.sizes);

final = sobol(sobol.N==finalN,:);

assert(height(final)==264);
assert(all(final.Resolved));
assert(all(final.IntervalAvailable));
assert(all(isfinite(final.Estimate)));
assert(all(isfinite(final.CI_Low)));
assert(all(isfinite(final.CI_High)));

parameters = unique(string(morris.Parameter),'stable');

qois = unique(string(morris.QoI),'stable');

D = numel(parameters);
Q = numel(qois);

assert(D==11);
assert(Q==8);

fprintf('Parameters: %d\n',D);
fprintf('Outputs: %d\n',Q);
fprintf('Final Sobol N: %d\n',finalN);
fprintf('Sobol replicates: %d\n',numel(C.seeds));

%% Scientific labels

parameterLabels = [
    "PCM heat capacity"
    "PCM latent heat"
    "PCM phase temperature"
    "PCM solar factor"
    "Air-ambient"
    "Air-PCM"
    "Air-soil"
    "PCM-soil"
    "Soil-ambient"
    "Water-gravel"
    "Gravel-air"
];

expectedParameters = [
    "PCM_HeatCapacity"
    "PCM_LatentHeat"
    "PCM_PhaseTemperature"
    "PCM_SolarFactor"
    "UA_AirFactor"
    "UA_AirPCMFactor"
    "UA_AirSoilFactor"
    "UA_PCMSoilFactor"
    "UA_SoilAmbientFactor"
    "UA_WaterGravelFactor"
    "UA_GravelAirFactor"
];

[found,loc] = ismember(parameters,expectedParameters);

assert(all(found));

parameterLabels = parameterLabels(loc);

expectedQoI = [
    "Air_Min"
    "Air_Max"
    "Air_Amplitude"
    "PCM_Max"
    "PCM_Max_NetHeat"
    "Gravel_Max_EnergyIncrease"
    "Gravel_Final_EnergyChange"
    "PhaseProxy_35to40_Duration"
];

qoiLabels = [
    "Air minimum"
    "Air maximum"
    "Air amplitude"
    "PCM maximum"
    "PCM maximum net heat"
    "Gravel maximum energy"
    "Gravel final energy change"
    "PCM 35-40 C duration (proxy)"
];

[found,loc] = ismember(qois,expectedQoI);

assert(all(found));

qoiLabels = qoiLabels(loc);

figures = strings(0,1);

%% Correlation heatmaps

methods = ["Pearson","Spearman","PRCC"];

for k = 1:numel(methods)

    T = screening( ...
        screening.Seed==0 & ...
        string(screening.Method)==methods(k),:);

    M = matrixByKey( ...
        T,parameters,qois,'Coefficient');

    stem = "screening_"+lower(methods(k));

    fig = newFigure(1400,850);

    cleanup = onCleanup(@() close(fig));

    ax = axes(fig);

    drawHeatmap(ax,M, ...
        parameterLabels,qoiLabels,[-1 1],true);

    title(ax,methods(k)+ ...
        " correlation | pooled N = 30000");

    saveFigure(fig,outDir,stem);

    figures(end+1,1) = stem;

    clear cleanup;

end

%% Sobol heatmaps

indexTypes = [
    "FirstOrder"
    "TotalOrder"
    "Interaction"
];

indexLabels = [
    "First-order index"
    "Total-order index"
    "Combined interaction contribution"
];

S = matrixByKey( ...
    final(string(final.IndexType)=="FirstOrder",:), ...
    parameters,qois,'Estimate');

ST = matrixByKey( ...
    final(string(final.IndexType)=="TotalOrder",:), ...
    parameters,qois,'Estimate');

I = matrixByKey( ...
    final(string(final.IndexType)=="Interaction",:), ...
    parameters,qois,'Estimate');

assert(max(abs(ST-S-I),[],'all')<1e-12);

commonLimits = [
    min([0;S(:);ST(:)])
    max([1;S(:);ST(:)])
].';

interactionLimit = max(abs(I),[],'all');

interactionLimit = max(interactionLimit,eps);

data = {S,ST,I};

for k = 1:3

    fig = newFigure(1400,850);

    cleanup = onCleanup(@() close(fig));

    ax = axes(fig);

    if k==3

        limits = [-interactionLimit interactionLimit];

        diverging = true;

    else

        limits = commonLimits;

        diverging = false;

    end

    drawHeatmap(ax,data{k}, ...
        parameterLabels,qoiLabels, ...
        limits,diverging);

    title(ax,indexLabels(k)+ ...
        " | conditional greenhouse UQ");

    stem = "sobol_"+lower(indexTypes(k));

    saveFigure(fig,outDir,stem);

    figures(end+1,1) = stem;

    clear cleanup;

end

%% Detailed figures for individual QoIs

blue = [0.12 0.35 0.65];
orange = [0.85 0.40 0.12];
green = [0.12 0.50 0.35];

for q = 1:Q

    fprintf('Exporting QoI %d/%d: %s\n', ...
        q,Q,qois(q));

    M = morris(string(morris.QoI)==qois(q),:);

    T = final(string(final.QoI)==qois(q),:);

    [~,order] = sort(ST(:,q),'descend');

    names = parameterLabels(order);

    fig = newFigure(1850,800);

    cleanup = onCleanup(@() close(fig));

    layout = tiledlayout(fig,1,3, ...
        'TileSpacing','compact', ...
        'Padding','loose');

    %% Morris effects

    ax = nexttile(layout);

    hold(ax,'on');

    muStar = matrixByKey( ...
        M,parameters,qois(q),'MuStar');

    sigma = matrixByKey( ...
        M,parameters,qois(q),'Sigma');

    muStar = muStar(order);
    sigma = sigma(order);

    yy = (1:D).';

    plot(ax,muStar,yy-0.14,'o', ...
        'Color',blue, ...
        'MarkerFaceColor',blue, ...
        'MarkerSize',6, ...
        'DisplayName','Mean absolute effect');

    plot(ax,sigma,yy+0.14,'s', ...
        'Color',orange, ...
        'MarkerFaceColor',orange, ...
        'MarkerSize',6, ...
        'DisplayName','Effect standard deviation');

    setParameterAxis(ax,names);

    unit = unique(string(M.Unit));

    assert(isscalar(unit));

    xlabel(ax,"Normalized-input effect ("+unit+")");

    title(ax,'Morris elementary effects');

    legend(ax,'Location','southoutside', ...
        'Box','off');

    %% First-order and total-order Sobol indices

    ax = nexttile(layout);

    hold(ax,'on');

    drawIntervals(ax,T,parameters(order), ...
        "FirstOrder",-0.15,blue,'o');

    drawIntervals(ax,T,parameters(order), ...
        "TotalOrder",0.15,orange,'s');

    setParameterAxis(ax,names);

    xline(ax,0,':','HandleVisibility','off');

    xlabel(ax,'Sensitivity index');

    title(ax,'Sobol first and total order');

    h1 = plot(ax,NaN,NaN,'o', ...
        'Color',blue, ...
        'MarkerFaceColor',blue);

    h2 = plot(ax,NaN,NaN,'s', ...
        'Color',orange, ...
        'MarkerFaceColor',orange);

    legend(ax,[h1 h2], ...
        {'First-order','Total-order'}, ...
        'Location','southoutside', ...
        'Box','off');

    %% Paired interaction contribution

    ax = nexttile(layout);

    hold(ax,'on');

    drawIntervals(ax,T,parameters(order), ...
        "Interaction",0,green,'o');

    setParameterAxis(ax,names);

    xline(ax,0,':','HandleVisibility','off');

    xlabel(ax,'Total-order minus first-order');

    title(ax,'Combined interaction contribution');

    title(layout, ...
        qoiLabels(q)+ ...
        " | N = "+string(finalN)+ ...
        " | 16 replicates | approximate 95% pointwise CI", ...
        'FontWeight','bold');

    stem = sprintf('greenhouse_qoi_%02d',q);

    saveFigure(fig,outDir,stem);

    figures(end+1,1) = string(stem);

    clear cleanup;

end

%% Greenhouse convergence diagnostics

fig = newFigure(1450,850);

cleanup = onCleanup(@() close(fig));

layout = tiledlayout(fig,1,2, ...
    'TileSpacing','compact', ...
    'Padding','loose');

ax = nexttile(layout);

hold(ax,'on');

colors = [blue;orange;green];

resolved = zeros(numel(C.sizes),3);

for k = 1:3

    T = C.convergence( ...
        string(C.convergence.IndexType)== ...
        indexTypes(k),:);

    T = sortrows(T,'N');

    assert(isequal(T.N(:),sort(C.sizes(:))));

    resolved(:,k) = 100*T.Resolved./T.Indices;

end

if isequal(resolved(:,1),resolved(:,2),resolved(:,3))

    semilogx(ax,sort(C.sizes(:)),resolved(:,1), ...
        '-o','LineWidth',2, ...
        'Color',green, ...
        'MarkerFaceColor',green, ...
        'DisplayName','All three index types');

else

    for k = 1:3

        semilogx(ax,sort(C.sizes(:)),resolved(:,k), ...
            '-o','LineWidth',1.8, ...
            'Color',colors(k,:), ...
            'DisplayName',indexLabels(k));

    end

end

set(ax,'XScale','log');

xlabel(ax,'Base sample size N');
ylabel(ax,'Resolved indices (%)');

title(ax,'Sensitivity convergence');

ylim(ax,[0 105]);

xticks(ax,C.sizes);

grid(ax,'on');

legend(ax,'Location','southoutside');

ax = nexttile(layout);

hold(ax,'on');

sizes = sort(C.sizes(:));

maxWidth = nan(size(sizes));
maxChange = nan(size(sizes));

for k = 1:numel(sizes)

    T = sobol(sobol.N==sizes(k),:);

    maxWidth(k) = max(T.HalfWidth, ...
        [],'omitnan');

    maxChange(k) = max(T.DeltaEstimate, ...
        [],'omitnan');

end

semilogx(ax,sizes,maxWidth,'-o', ...
    'LineWidth',1.8,'Color',blue, ...
    'DisplayName','Maximum CI half-width');

semilogx(ax,sizes,maxChange,'-s', ...
    'LineWidth',1.8,'Color',orange, ...
    'DisplayName','Maximum estimate change');

if C.halfWidthTolerance==C.changeTolerance

    thresholdLabel = 'Precision and change threshold';

else

    thresholdLabel = 'Precision threshold';

end

yline(ax,C.halfWidthTolerance,'--', ...
    thresholdLabel,'HandleVisibility','off');

if C.changeTolerance~=C.halfWidthTolerance

    yline(ax,C.changeTolerance,':', ...
        'Change threshold','HandleVisibility','off');

end

xlabel(ax,'Base sample size N');
ylabel(ax,'Absolute index uncertainty or change');

set(ax,'XScale','log');

title(ax,'Prespecified acceptance criteria');

xticks(ax,sizes);

grid(ax,'on');

legend(ax,'Location','southoutside');

title(layout,'Greenhouse conditional Sobol convergence');

stem = "greenhouse_convergence";

saveFigure(fig,outDir,stem);

figures(end+1,1) = stem;

clear cleanup;

%% Analytical benchmark convergence

analytical = readtable(fullfile(stage8, ...
    'sobol_convergence_summary.csv'));

functions = unique( ...
    string(analytical.Function),'stable');

types = unique( ...
    string(analytical.IndexType),'stable');

samplingMethods = unique( ...
    string(analytical.Method),'stable');

assert(numel(functions)==2);
assert(numel(types)==3);
assert(numel(samplingMethods)==2);

fig = newFigure(1600,1000);

cleanup = onCleanup(@() close(fig));

layout = tiledlayout(fig,2,3, ...
    'TileSpacing','compact', ...
    'Padding','loose');

for f = 1:numel(functions)

    for t = 1:numel(types)

        ax = nexttile(layout);

        hold(ax,'on');

        for m = 1:numel(samplingMethods)

            T = analytical( ...
                string(analytical.Function)==functions(f) & ...
                string(analytical.IndexType)==types(t) & ...
                string(analytical.Method)==samplingMethods(m),:);

            T = sortrows(T,'N');

            assert(all(T.AggregateRMSE>0));

            loglog(ax,T.N,T.AggregateRMSE, ...
                '-o','LineWidth',1.8, ...
                'Color',colors(m,:), ...
                'DisplayName',upper(samplingMethods(m)));

        end

        set(ax,'XScale','log','YScale','log');

        xlabel(ax,'Base sample size N');
        ylabel(ax,'Aggregate RMSE');

        title(ax,functions(f)+" | "+types(t), ...
            'Interpreter','none');

        grid(ax,'on');

        xticks(ax,[256 1024 4096 16384]);

        if f==1 && t==1

            legendAxes = ax;

        end

    end

end

lgd = legend(legendAxes, ...
    {'MC','Scrambled Sobol QMC'}, ...
    'Orientation','horizontal', ...
    'Box','off', ...
    'AutoUpdate','off');

lgd.Layout.Tile = 'south';

title(layout, ...
    'Analytical benchmarks | equal model evaluation budgets');

stem = "analytical_convergence";

saveFigure(fig,outDir,stem);

figures(end+1,1) = stem;

clear cleanup;

%% Empirical pointwise coverage

coverage = readtable(fullfile(stage8, ...
    'sobol_coverage_results.csv'));

fig = newFigure(1500,850);

cleanup = onCleanup(@() close(fig));

layout = tiledlayout(fig,2,3, ...
    'TileSpacing','compact', ...
    'Padding','loose');

for f = 1:numel(functions)

    for t = 1:numel(types)

        ax = nexttile(layout);

        hold(ax,'on');

        for m = 1:numel(samplingMethods)

            T = coverage( ...
                string(coverage.Function)==functions(f) & ...
                string(coverage.IndexType)==types(t) & ...
                string(coverage.Method)==samplingMethods(m),:);

            nValues = unique(T.N);

            for j = 1:numel(nValues)

                x = j+0.18*(m-1.5);

                values = 100*T.CoverageAll( ...
                    T.N==nValues(j));

                assert(~isempty(values));

                plot(ax,[x x], ...
                    [min(values) max(values)], ...
                    'Color',colors(m,:), ...
                    'LineWidth',2, ...
                    'HandleVisibility','off');

                plot(ax,x,mean(values),'o', ...
                    'Color',colors(m,:), ...
                    'MarkerFaceColor',colors(m,:), ...
                    'HandleVisibility','off');

            end

        end

        yline(ax,95,':','Nominal 95%', ...
            'HandleVisibility','off');

        xticks(ax,1:numel(nValues));

        xticklabels(ax,string(nValues));

        xlim(ax,[0.5 numel(nValues)+0.5]);

        ylim(ax,[85 101]);

        xlabel(ax,'Base sample size N');
        ylabel(ax,'Empirical coverage (%)');

        title(ax,functions(f)+" | "+types(t), ...
            'Interpreter','none');

        grid(ax,'on');

        if f==1 && t==1

            h1 = plot(ax,NaN,NaN,'o-', ...
                'Color',colors(1,:));

            h2 = plot(ax,NaN,NaN,'o-', ...
                'Color',colors(2,:));

            coverageAxes = ax;
            coverageHandles = [h1 h2];

        end

    end

end

lgd = legend(coverageAxes,coverageHandles, ...
    {'MC','Scrambled Sobol QMC'}, ...
    'Orientation','horizontal', ...
    'Box','off', ...
    'AutoUpdate','off');

lgd.Layout.Tile = 'south';

title(layout, ...
    'Empirical pointwise coverage | mean and parameter range');

stem = "analytical_coverage";

saveFigure(fig,outDir,stem);

figures(end+1,1) = stem;

clear cleanup;

%% Preserve the original statistical tables

files = {
    fullfile(stage9,'greenhouse_screening.csv')
    fullfile(stage9,'morris','greenhouse_morris_results.csv')
    fullfile(stage9,'sobol','greenhouse_sobol_results.csv')
    fullfile(stage9,'sobol','greenhouse_sobol_final.csv')
    fullfile(stage9,'sobol','greenhouse_sobol_convergence.csv')
    fullfile(stage8,'sobol_convergence_summary.csv')
    fullfile(stage8,'sobol_coverage_results.csv')
};

for k = 1:numel(files)

    assert(isfile(files{k}));

    [~,name,ext] = fileparts(files{k});

    copyfile(files{k},fullfile(outDir,[name ext]));

end

%% Structured report

report.version = '1.2.0';

report.parameters = parameters;
report.qois = qois;

report.parameterLabels = parameterLabels;
report.qoiLabels = qoiLabels;

report.screening = screening;
report.morris = morris;
report.sobol = sobol;
report.finalSobol = final;

report.convergence = C.convergence;

report.analyticalConvergence = analytical;

report.empiricalCoverage = coverage;

report.baseSampleSize = finalN;

report.seeds = C.seeds;

report.confidenceLevel = 0.95;

report.figures = figures;

report.independentInputs = true;

report.conditionalUQ = true;

report.independentExperimentalValidation = false;

assert(numel(figures)==17);
assert(numel(unique(figures))==17);

save(fullfile(outDir,'sensitivity_report.mat'), ...
    'report','-v7.3');

fprintf('\nFigures exported: %d\n',numel(figures));

fprintf('Original CSV tables copied: %d\n',numel(files));

fprintf('\nSCIENTIFIC GSA EXPORT COMPLETED\n');

end


%% Local helpers

function M = matrixByKey(T,parameters,qois,valueName)

M = nan(numel(parameters),numel(qois));

values = T.(valueName);

for i = 1:numel(parameters)

    for j = 1:numel(qois)

        mask = ...
            string(T.Parameter)==parameters(i) & ...
            string(T.QoI)==qois(j);

        assert(nnz(mask)==1, ...
            'Invalid or duplicated parameter/QoI key.');

        M(i,j) = values(mask);

    end

end

end


function fig = newFigure(w,h)

fig = figure( ...
    'Visible','off', ...
    'Color','w', ...
    'Position',[100 100 w h]);

end


function drawHeatmap(ax,M,parameters,qois,limits,diverging)

im = imagesc(ax,M,limits);

im.AlphaData = isfinite(M);

ax.Color = [0.88 0.88 0.88];

if diverging

    x = linspace(0,1,257).';

    cmap = interp1([0 0.5 1], ...
        [0.12 0.35 0.65; ...
         0.98 0.98 0.98; ...
         0.75 0.18 0.12],x);

else

    cmap = parula(256);

end

colormap(ax,cmap);

colorbar(ax);

xticks(ax,1:numel(qois));
xticklabels(ax,qois);

xtickangle(ax,35);

yticks(ax,1:numel(parameters));
yticklabels(ax,parameters);

set(ax,'TickLabelInterpreter','none');

xlabel(ax,'Quantity of interest');
ylabel(ax,'Uncertain parameter group');

end


function setParameterAxis(ax,names)

D = numel(names);

yticks(ax,1:D);

yticklabels(ax,names);

ylim(ax,[0.5 D+0.5]);

set(ax,'YDir','reverse', ...
    'TickLabelInterpreter','none');

grid(ax,'on');

end


function drawIntervals(ax,T,parameters,indexType,offset,color,marker)

for i = 1:numel(parameters)

    R = T( ...
        string(T.Parameter)==parameters(i) & ...
        string(T.IndexType)==indexType,:);

    assert(height(R)==1);

    y = i+offset;

    if R.IntervalAvailable && ...
            isfinite(R.CI_Low) && ...
            isfinite(R.CI_High)

        plot(ax,[R.CI_Low R.CI_High],[y y], ...
            'Color',color, ...
            'LineWidth',1.8, ...
            'HandleVisibility','off');

    end

    if isfinite(R.Estimate)

        plot(ax,R.Estimate,y,marker, ...
            'Color',color, ...
            'MarkerFaceColor',color, ...
            'MarkerSize',6, ...
            'HandleVisibility','off');

    end

end

end


function saveFigure(fig,outDir,stem)

set(findall(fig,'Type','axes'), ...
    'FontName','DejaVu Sans', ...
    'FontSize',11);

set(findall(fig,'Type','legend'), ...
    'FontName','DejaVu Sans', ...
    'FontSize',12);

drawnow;

exportgraphics(fig, ...
    fullfile(outDir,stem+".pdf"), ...
    'ContentType','vector');

exportgraphics(fig, ...
    fullfile(outDir,stem+".png"), ...
    'Resolution',300);

savefig(fig,fullfile(outDir,stem+".fig"));

end
