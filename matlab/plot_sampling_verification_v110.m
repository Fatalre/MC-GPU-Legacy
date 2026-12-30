function plot_sampling_verification_v110(inFile,outDir)

if ~isfolder(outDir)
    mkdir(outDir);
end

T = readtable(inFile);

names = unique(string(T.Function),'stable');

methods = ["MC","LHS","Sobol"];

colors = [
    0.15 0.35 0.65
    0.15 0.60 0.35
    0.85 0.40 0.10
];

markers = {'o','s','^'};

fig = figure( ...
    'Visible','off', ...
    'Color','w', ...
    'Position',[100 100 1350 850]);

cleanup = onCleanup(@() close(fig));

layout = tiledlayout(fig,2,3, ...
    'TileSpacing','compact', ...
    'Padding','compact');

for k = 1:numel(names)

    ax = nexttile(layout);

    hold(ax,'on');

    curves = gobjects(1,numel(methods));

    for m = 1:numel(methods)

        mask = ...
            string(T.Function)==names(k) & ...
            string(T.Method)==methods(m);

        A = sortrows(T(mask,:),'N');

        valid = A.RMSE>0 & isfinite(A.RMSE);

        curves(m) = loglog(ax, ...
            A.N(valid),A.RMSE(valid), ...
            ['-' markers{m}], ...
            'LineWidth',1.8, ...
            'MarkerSize',7, ...
            'Color',colors(m,:), ...
            'DisplayName',methods(m));

    end

    set(ax,'XScale','log','YScale','log');

    xlabel(ax,'Samples per replicate');

    ylabel(ax,'RMSE');

    title(ax,names(k));

    grid(ax,'on');

    if k==1

        lgd = legend(ax,curves,cellstr(methods), ...
            'FontSize',14, ...
            'Box','off', ...
            'AutoUpdate','off');

    end

end

% Use the unused sixth tile for the common legend.
lgd.Layout.Tile = 6;

title(layout, ...
    'Equal-budget analytical sampling verification', ...
    'FontWeight','bold');

set(findall(fig,'Type','axes'), ...
    'FontName','DejaVu Sans', ...
    'FontSize',12);

drawnow;

exportgraphics(fig,fullfile( ...
    outDir,'sampling_convergence.pdf'), ...
    'ContentType','vector');

exportgraphics(fig,fullfile( ...
    outDir,'sampling_convergence.png'), ...
    'Resolution',300);

savefig(fig,fullfile( ...
    outDir,'sampling_convergence.fig'));

fprintf('\nSAMPLING CONVERGENCE FIGURES EXPORTED\n');

end
