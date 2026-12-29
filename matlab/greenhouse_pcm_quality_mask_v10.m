function greenhouse_pcm_quality_mask_v10(refRoot)

B = load(fullfile(refRoot, ...
    'uq_candidate17','temporal_baseline.mat'));

R = load(fullfile(refRoot, ...
    'uq_candidate17','refit_reduced.mat'));

Y = B.Yexp;
time = B.time;

N = size(Y,1);

plateauTemperature = 30.30;

temperatureTolerance = 1e-9;

minDuration_s = 600;

minSamples = ceil(minDuration_s/B.Ts)+1;

candidate = abs(Y(:,2)-plateauTemperature) ...
    <=temperatureTolerance;

edges = diff([false;candidate;false]);

starts = find(edges==1);

ends = find(edges==-1)-1;

invalidPCM = false(N,1);

rows = {};

fprintf('\n========== PCM QUALITY AUDIT ==========\n');

for k = 1:numel(starts)

    first = starts(k);
    last = ends(k);

    n = last-first+1;

    if n>=minSamples

        invalidPCM(first:last) = true;

        duration = time(last)-time(first);

        fprintf(['Fault plateau: %d:%d | ' ...
            '%.4f h | %d samples\n'], ...
            first,last,duration/3600,n);

        rows(end+1,:) = {
            first,last,time(first),time(last), ...
            duration,n,plateauTemperature};

    end

end

segments = cell2table(rows,'VariableNames',{
    'FirstRow','LastRow','StartTime_s','EndTime_s', ...
    'Duration_s','Samples','Temperature_C'});

disp(segments);

validPCM = ~invalidPCM;

validMask = true(size(Y));

validMask(:,2) = validPCM;

fprintf('Total PCM observations: %d\n',N);

fprintf('Flagged PCM observations: %d\n',nnz(invalidPCM));

fprintf('Retained PCM observations: %d\n',nnz(validPCM));

fprintf('Flagged fraction: %.4f %%\n', ...
    100*nnz(invalidPCM)/N);

%% Reevaluate the existing models without re-estimation

models = {
    'Original17',R.Ybefore
    'ReducedRefit',R.Yafter
};

metricsRows = {};

for m = 1:size(models,1)

    name = models{m,1};

    sim = models{m,2};

    e = sim(:,2)-Y(:,2);

    allRMSE = sqrt(mean(e.^2));

    validRMSE = sqrt(mean(e(validPCM).^2));

    validMAE = mean(abs(e(validPCM)));

    allBias = mean(e);

    validBias = mean(e(validPCM));

    metricsRows(end+1,:) = {
        name,allRMSE,validRMSE,validMAE, ...
        allBias,validBias,nnz(validPCM)};

end

metrics = cell2table(metricsRows,'VariableNames',{
    'Model','All_RMSE_K','Retained_RMSE_K', ...
    'Retained_MAE_K','All_Bias_K', ...
    'Retained_Bias_K','RetainedSamples'});

fprintf('\n========== QUALITY-FILTERED METRICS ==========\n');

disp(metrics);

%% Save quality mask without altering source data

outDir = fullfile(refRoot,'uq_candidate17');

save(fullfile(outDir,'pcm_quality_mask.mat'), ...
    'validMask','validPCM','invalidPCM', ...
    'segments','metrics','time', ...
    'plateauTemperature','temperatureTolerance', ...
    'minDuration_s','minSamples');

writetable(segments,fullfile(outDir, ...
    'pcm_quality_segments.csv'));

writetable(metrics,fullfile(outDir, ...
    'pcm_quality_filtered_metrics.csv'));

flags = table(time,Y(:,2),invalidPCM, ...
    'VariableNames',{
    'Time_s','PCM_C','FaultFlag'});

writetable(flags,fullfile(outDir, ...
    'pcm_quality_flags.csv'));

fprintf('\nPCM QUALITY MASK COMPLETED\n');

end
