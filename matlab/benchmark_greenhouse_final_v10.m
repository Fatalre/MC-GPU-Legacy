function benchmark_greenhouse_final_v10(refRoot,outDir)

A = load(fullfile(refRoot, ...
    'mc_candidate17_v10','seed_31001','inputs.mat'));

R = load(fullfile(refRoot, ...
    'mc_candidate17_v10','seed_31001','mc_results.mat'));

V = load(fullfile(refRoot, ...
    'uq_candidate17','qoi_gpu_verification.mat'));

sizes = [26 520 5000 10000];

tol = V.tolCPU;

variant = 'fma';

repeats = 3;

assert(gpuDeviceCount>=2);

if ~isfolder(outDir)
    mkdir(outDir);
end

%% Parallel pool startup, measured separately

timer = tic;

pool = gcp('nocreate');

if isempty(pool)

    pool = parpool('Processes',2);

end

poolStartupSeconds = toc(timer);

assert(pool.NumWorkers==2);

rows = {};
raw = {};

fprintf('\n========== FINAL FP64 BENCHMARK ==========\n');

fprintf('Pool startup: %.6f s\n',poolStartupSeconds);

for N = sizes

    P = A.P(1:N,:);

    Qref = R.Q(1:N,:);

    fprintf('\n========== N = %d ==========\n',N);

    singleTimes = zeros(2,1);

    %% Single GPU

    for deviceID = 1:2

        d = gpuDevice(deviceID);

        greenhouse_qoi_ptx( ...
            P,A.U,A.x0,A.Ts,A.h,A.startRow,variant);

        wait(d);

        times = zeros(repeats,1);

        maxError = 0;
        maxClosure = 0;

        for k = 1:repeats

            timer = tic;

            [Q,D] = greenhouse_qoi_ptx( ...
                P,A.U,A.x0,A.Ts,A.h,A.startRow,variant);

            wait(d);

            times(k) = toc(timer);

            err = abs(Q-Qref);

            assert(all(err<=tol,'all'));
            assert(all(D.Finite));
            assert(all(D.EnergyClosure<=1e-3));

            maxError = max(maxError,max(err,[],'all'));

            maxClosure = max(maxClosure, ...
                max(D.EnergyClosure));

        end

        elapsed = median(times);

        singleTimes(deviceID) = elapsed;

        rows(end+1,:) = {
            N,d.Name,NaN,NaN, ...
            elapsed,min(times),max(times), ...
            N/elapsed,maxError,maxClosure,true
        };

        raw{end+1,1} = struct( ...
            'N',N,'Backend',d.Name,'Times',times);

        fprintf('%s: %.6f s | %.2f samples/s\n', ...
            d.Name,elapsed,N/elapsed);

    end

    if N<520
        continue;
    end

    %% Dual GPU

    rates = N./singleTimes;

    calibrated = rates(1)/sum(rates);

    splits = unique([0.5 0.72 calibrated]);

    for split = splits

        greenhouse_qoi_multigpu( ...
            P,A.U,A.x0,A.Ts,A.h, ...
            A.startRow,variant,split);

        times = zeros(repeats,1);

        maxError = 0;
        maxClosure = 0;

        for k = 1:repeats

            timer = tic;

            [Q,D,info] = greenhouse_qoi_multigpu( ...
                P,A.U,A.x0,A.Ts,A.h, ...
                A.startRow,variant,split);

            times(k) = toc(timer);

            err = abs(Q-Qref);

            assert(all(err<=tol,'all'));
            assert(all(D.Finite));
            assert(all(D.EnergyClosure<=1e-3));

            maxError = max(maxError,max(err,[],'all'));

            maxClosure = max(maxClosure, ...
                max(D.EnergyClosure));

        end

        elapsed = median(times);

        rows(end+1,:) = {
            N,'Dual GPU',split,info.M6000Fraction, ...
            elapsed,min(times),max(times), ...
            N/elapsed,maxError,maxClosure,true
        };

        raw{end+1,1} = struct( ...
            'N',N,'Backend','Dual GPU', ...
            'Split',split,'Times',times);

        fprintf(['Dual GPU %.4f/%.4f: %.6f s | ' ...
            '%.2f samples/s\n'], ...
            info.M6000Fraction, ...
            1-info.M6000Fraction, ...
            elapsed,N/elapsed);

        fprintf('Speedup vs M6000: %.4fx\n', ...
            singleTimes(1)/elapsed);

    end

end

results = cell2table(rows,'VariableNames',{
    'N','Backend','RequestedSplit','ActualSplit', ...
    'Median_s','Min_s','Max_s','SamplesPerSecond', ...
    'MaxQoIError','MaxEnergyClosure','Passed'});

disp(results);

writetable(results,fullfile(outDir, ...
    'greenhouse_final_gpu_benchmark.csv'));

save(fullfile(outDir, ...
    'greenhouse_final_gpu_benchmark.mat'), ...
    'results','raw','sizes','variant','repeats', ...
    'poolStartupSeconds','tol','-v7.3');

fprintf('\n========== FASTEST CONFIGURATIONS ==========\n');

for N = sizes

    subset = results(results.N==N,:);

    [~,idx] = min(subset.Median_s);

    disp(subset(idx,:));

end

assert(all(results.Passed));

fprintf('\nFINAL GPU BENCHMARK PASSED\n');

end
