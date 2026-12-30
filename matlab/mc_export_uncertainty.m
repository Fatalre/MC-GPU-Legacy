function report = mc_export_uncertainty( ...
    Y,method,probabilities,thresholds, ...
    outDir,labels,units,alpha)

if nargin<8
    alpha = 0.05;
end

method = upper(string(method));

assert(isscalar(method));

assert(ismember(method,["MC","LHS","SOBOL"]));

D = size(Y,2);

labels = string(labels(:));

units = string(units(:));

assert(numel(labels)==D);

assert(numel(units)==D);

if method=="MC"

    mode = 'iid';

else

    mode = 'replicates';

end

if ~isfolder(outDir)
    mkdir(outDir);
end

assert(~isfile(fullfile(outDir,'uncertainty_report.mat')), ...
    'Report already exists. Use a fresh output directory.');

%% Statistical analysis

S = mc_tail_uncertainty( ...
    Y,probabilities,thresholds,mode,alpha);

if method=="MC"

    meanInputs = double(Y);

else

    meanInputs = reshape( ...
        permute(mean(double(Y),1),[3 2 1]), ...
        size(Y,3),D);

end

M = mc_mean_uncertainty( ...
    meanInputs,mode,alpha);

meanLow = M.lower(:);

meanHigh = M.upper(:);

% Do not present zero-width Student-t intervals
% as informative when variance is unresolved.

meanLow(M.degenerateVariance(:)) = NaN;

meanHigh(M.degenerateVariance(:)) = NaN;

meanTable = table( ...
    labels,units, ...
    M.estimate(:), ...
    M.standardError(:), ...
    meanLow,meanHigh, ...
    ~M.degenerateVariance(:), ...
    'VariableNames',{
    'Quantity'
    'Unit'
    'Mean'
    'StandardError'
    'CI_Low'
    'CI_High'
    'IntervalAvailable'
}.');

%% Add human-readable labels

quantiles = S.quantiles;

quantiles.Quantity = labels(quantiles.Output);

quantiles.Unit = units(quantiles.Output);

exceedance = S.exceedance;

exceedance.Quantity = labels(exceedance.Output);

exceedance.ThresholdUnit = units(exceedance.Output);

%% Export tables

writetable(meanTable,fullfile( ...
    outDir,'mean_uncertainty.csv'));

writetable(quantiles,fullfile( ...
    outDir,'quantile_uncertainty.csv'));

writetable(exceedance,fullfile( ...
    outDir,'exceedance_uncertainty.csv'));

%% Metadata

report.method = char(method);

report.mode = mode;

report.matlabRelease = version('-release');

report.sampleSize = size(Y,1);

report.replicates = size(Y,3);

report.totalEvaluations = ...
    size(Y,1)*size(Y,3);

report.confidenceLevel = 1-alpha;

report.labels = labels;

report.units = units;

report.mean = meanTable;

report.quantiles = quantiles;

report.exceedance = exceedance;

report.meanDiagnostics = M;

report.tailDiagnostics = S;

report.figures = strings(D,1);

%% Publication figures

for d = 1:D

    pooled = sort(reshape(Y(:,d,:),[],1));

    n = numel(pooled);

    F = (1:n).'/n;

    Q = quantiles(quantiles.Output==d,:);

    E = exceedance(exceedance.Output==d,:);

    fig = figure( ...
        'Visible','off', ...
        'Color','w', ...
        'Position',[100 100 1500 650]);

    cleanup = onCleanup(@() close(fig));

    layout = tiledlayout(fig,1,3, ...
        'TileSpacing','compact', ...
        'Padding','compact');

    %% Empirical CDF

    ax = nexttile(layout);

    stairs(ax,[pooled(1);pooled], ...
        [0;F], ...
        'LineWidth',1.8, ...
        'Color',[0.12 0.35 0.62]);

    hold(ax,'on');

    xline(ax,E.Threshold,'--', ...
        'Threshold','Color',[0.75 0.2 0.15]);

    scatter(ax,Q.Estimate,Q.Probability, ...
        35,'filled', ...
        'MarkerFaceColor',[0.15 0.55 0.35]);

    xlabel(ax,labels(d)+" ("+units(d)+")");

    ylabel(ax,'Cumulative probability');

    title(ax,'Empirical CDF');

    ylim(ax,[0 1]);

    grid(ax,'on');

    %% Quantile uncertainty

    ax = nexttile(layout);

    hold(ax,'on');

    omitted = 0;

    % Explicit legend handles for exported figures.
    hEstimate = scatter(ax,NaN,NaN,35,'filled', ...
        'MarkerFaceColor',[0.12 0.35 0.62]);

    hPrimary = plot(ax,NaN,NaN, ...
        'LineWidth',2, ...
        'Color',[0.3 0.3 0.3]);

    hApprox = plot(ax,NaN,NaN, ...
        'LineWidth',2, ...
        'Color',[0.85 0.45 0.1]);

    for j = 1:height(Q)

        y = j;

        if Q.IntervalAvailable(j) && ...
                isfinite(Q.CI_Low(j)) && ...
                isfinite(Q.CI_High(j))

            plot(ax, ...
                [Q.CI_Low(j) Q.CI_High(j)], ...
                [y y], ...
                'LineWidth',2, ...
                'Color',[0.3 0.3 0.3]);

        else

            omitted = omitted+1;

        end

        if Q.ApproxIntervalAvailable(j)

            plot(ax, ...
                [Q.ApproxCI_Low(j) ...
                 Q.ApproxCI_High(j)], ...
                [y+0.15 y+0.15], ...
                'LineWidth',2, ...
                'Color',[0.85 0.45 0.1]);

        end

        scatter(ax,Q.Estimate(j),y, ...
            32,'filled', ...
            'MarkerFaceColor',[0.12 0.35 0.62]);

    end

    yticks(ax,1:height(Q));

    yticklabels(ax, ...
        compose('P%g',100*Q.Probability));

    ylim(ax,[0.5 height(Q)+0.5]);

    xlabel(ax,labels(d)+" ("+units(d)+")");

    title(ax,'Quantile uncertainty');

    if any(Q.ApproxIntervalAvailable)

        legend(ax,[hEstimate hPrimary hApprox], ...
            {'Estimate','Primary CI','Approximate CI'}, ...
            'Location','southoutside', ...
            'Box','off', ...
            'AutoUpdate','off');

    else

        legend(ax,[hEstimate hPrimary], ...
            {'Estimate','Primary CI'}, ...
            'Location','southoutside', ...
            'Box','off', ...
            'AutoUpdate','off');

    end

    grid(ax,'on');

    if omitted>0

        subtitle(ax,sprintf( ...
            '%d unbounded/unavailable primary CI(s): see CSV', ...
            omitted));

    end

    %% Exceedance uncertainty

    ax = nexttile(layout);

    hold(ax,'on');

    if E.IntervalAvailable

        plot(ax,[E.CI_Low E.CI_High], ...
            [1 1],'LineWidth',2.5, ...
            'Color',[0.3 0.3 0.3]);

    end

    scatter(ax,E.Estimate,1, ...
        35,'filled', ...
        'MarkerFaceColor',[0.12 0.35 0.62]);

    if E.ApproxIntervalAvailable

        plot(ax, ...
            [E.ApproxCI_Low E.ApproxCI_High], ...
            [2 2],'LineWidth',2.5, ...
            'Color',[0.85 0.45 0.1]);

        scatter(ax,E.Estimate,2, ...
            35,'filled', ...
            'MarkerFaceColor',[0.85 0.45 0.1]);

    else

        text(ax,0.5,2,'Not available', ...
            'HorizontalAlignment','center');

    end

    yticks(ax,[1 2]);

    yticklabels(ax,{'Primary','Approximate'});

    ylim(ax,[0.5 2.5]);

    xlim(ax,[0 1]);

    xlabel(ax,'Probability');

    title(ax,sprintf('P(Q > %.4g)',E.Threshold));

    grid(ax,'on');

    %% Common title and export

    title(layout, ...
        method+" | "+labels(d)+ ...
        " | "+string(report.totalEvaluations)+ ...
        " evaluations | "+ ...
        string(100*(1-alpha))+"% pointwise CI", ...
        'FontWeight','bold');

    set(findall(fig,'Type','axes'), ...
        'FontName','DejaVu Sans', ...
        'FontSize',12);

    drawnow;

    stem = sprintf('qoi_%02d',d);

    exportgraphics(fig, ...
        fullfile(outDir,[stem '.pdf']), ...
        'ContentType','vector');

    exportgraphics(fig, ...
        fullfile(outDir,[stem '.png']), ...
        'Resolution',300);

    savefig(fig,fullfile(outDir,[stem '.fig']));

    report.figures(d) = stem;

    clear cleanup;

end

%% Save structured report

save(fullfile(outDir,'uncertainty_report.mat'), ...
    'report','-v7.3');

fprintf('\nUNCERTAINTY REPORT EXPORTED\n');

fprintf('Method: %s\n',method);

fprintf('Outputs: %d\n',D);

fprintf('Directory: %s\n',outDir);

end
