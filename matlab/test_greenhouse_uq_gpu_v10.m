function test_greenhouse_uq_gpu_v10(refRoot)

outDir = fullfile(refRoot,'uq_candidate17');

D = load(fullfile(outDir,'uq_domain_verification.mat'));

R = load(fullfile(outDir,'physical_refinement.mat'));

outFile = fullfile(outDir,'uq_domain_gpu.mat');

assert(~isfile(outFile), ...
    'GPU domain verification already exists.');

caseDir = fullfile(outDir,'domain_checkpoints');

U = R.U;

x0 = R.x0(:);

Ts = R.Ts;

h = D.selectedStep;

assert(isfinite(h));

N = size(U,1);
Ncases = size(D.P,1);

%% Assemble common GPU workload

P = [];
stopRows = [];
caseIDs = [];

Xcpu = [];
Ycpu = [];
Ecpu = [];

Xref = [];
Yref = [];
Eref = [];

energyScale = [];

for i = 1:Ncases

    C = load(fullfile(caseDir, ...
        sprintf('case_%03d.mat',i)));

    assert(isequal(C.p,D.P(i,:).'));

    k = find(C.stepSizes==h,1);

    assert(~isempty(k));

    rk = C.trajectories{k};

    % Sample every 30 minutes, plus critical points

    ids = [1:180:N,8640,8641,N].';

    for j = 1:9

        [~,imin] = min(C.Zref(:,j));
        [~,imax] = max(C.Zref(:,j));

        [~,imaxError] = max(abs( ...
            rk.Z(:,j)-C.Zref(:,j)));

        ids = [ids;imin;imax;imaxError];

    end

    thresholds = [35,C.p(11),40];

    for threshold = thresholds

        v = C.Zref(:,7)-threshold;

        crossings = find( ...
            (v(1:end-1)<=0 & v(2:end)>0) | ...
            (v(1:end-1)>=0 & v(2:end)<0));

        ids = [
            ids
            crossings
            crossings+1
        ];

    end

    ids = unique(ids);

    ids = ids(ids>=1 & ids<=N);

    count = numel(ids);

    P = [P;repmat(C.p.',count,1)];

    stopRows = [stopRows;ids];

    caseIDs = [caseIDs;repmat(i,count,1)];

    Xcpu = [Xcpu;rk.Z(ids,1:9)];
    Ycpu = [Ycpu;rk.Y(ids,:)];
    Ecpu = [Ecpu;rk.Z(ids,10:12)];

    Xref = [Xref;C.Zref(ids,1:9)];
    Yref = [Yref;C.Yref(ids,:)];
    Eref = [Eref;C.Zref(ids,10:12)];

    scale = max(1,max(abs(C.Zref(:,10:12)),[],1));

    energyScale = [
        energyScale
        repmat(scale,count,1)
    ];

end

fprintf('\n========== GPU UQ DOMAIN VERIFICATION ==========\n');

fprintf('Stress cases: %d\n',Ncases);

fprintf('Total trajectory checkpoints: %d\n', ...
    numel(stopRows));

fprintf('RK4 step: %.6f s\n',h);

assert(gpuDeviceCount>=2);

%% GPU comparisons

rows = {};
summaryRows = {};

for deviceID = 1:gpuDeviceCount

    d = gpuDevice(deviceID);

    fprintf('\n========== %s ==========\n',d.Name);

    for precision = ["double","single"]

        for variant = ["arrayfun","strict","fma"]

            fprintf('\nPrecision: %s | Mode: %s\n', ...
                precision,variant);

            timer = tic;

            if variant=="arrayfun"

                if precision=="double"

                    [X,Y,E] = greenhouse_rk4_gpu64_energy( ...
                        P,U,x0,Ts,h,stopRows);

                else

                    [X,Y,E] = greenhouse_rk4_gpu32_energy( ...
                        P,U,x0,Ts,h,stopRows);

                end

            else

                [X,Y,E] = greenhouse_rk4_ptx( ...
                    P,U,x0,Ts,h, ...
                    precision,variant,stopRows);

            end

            wait(d);

            elapsed = toc(timer);

            X = double(X);
            Y = double(Y);
            E = double(E);

            assert(isequal(size(X),size(Xcpu)));
            assert(isequal(size(Y),size(Ycpu)));
            assert(isequal(size(E),size(Ecpu)));

            if precision=="single"

                Pc = double(single(P));
                xc = double(single(x0));

                precisionTol = 0.005;

            else

                Pc = P;
                xc = x0;

                precisionTol = 1e-9;

            end

            %% Energy closure, each realization

            Eair = Pc(:,1).*(X(:,1)-xc(1));

            Egravel = sum( ...
                Pc(:,13:16).* ...
                (X(:,3:6)-xc(3:6).'),2);

            Efloor = Pc(:,27).*(X(:,9)-xc(9));

            closure = abs( ...
                Eair+Egravel+Efloor+E(:,1)-E(:,2)) ...
                ./max(1,E(:,3));

            %% Verify each deterministic case

            modeRows = {};

            for i = 1:Ncases

                idx = caseIDs==i;

                finite = ...
                    all(isfinite(X(idx,:)),'all') && ...
                    all(isfinite(Y(idx,:)),'all') && ...
                    all(isfinite(E(idx,:)),'all');

                stateError = max( ...
                    abs(X(idx,:)-Xcpu(idx,:)),[],'all');

                outputError = max( ...
                    abs(Y(idx,:)-Ycpu(idx,:)),[],'all');

                totalStateError = max( ...
                    abs(X(idx,:)-Xref(idx,:)),[],'all');

                totalOutputError = max( ...
                    abs(Y(idx,:)-Yref(idx,:)),[],'all');

                energyError = max( ...
                    abs(E(idx,:)-Eref(idx,:)) ...
                    ./energyScale(idx,:),[],'all');

                energyClosure = max(closure(idx));

                %% Phase threshold consistency

                mismatch = 0;
                outside = 0;

                thresholds = [35,D.P(i,11),40];

                for threshold = thresholds

                    a = Xcpu(idx,7)>=threshold;
                    b = X(idx,7)>=threshold;

                    diffMask = a~=b;

                    near = abs( ...
                        Xcpu(idx,7)-threshold)<=0.005;

                    mismatch = mismatch+nnz(diffMask);

                    outside = outside+ ...
                        nnz(diffMask & ~near);

                end

                passed = finite && ...
                    stateError<=precisionTol && ...
                    outputError<=precisionTol && ...
                    totalStateError<=0.01 && ...
                    totalOutputError<=0.01 && ...
                    energyError<=1e-3 && ...
                    energyClosure<=1e-3 && ...
                    outside==0;

                modeRows(end+1,:) = {
                    d.Name, ...
                    char(precision), ...
                    char(variant), ...
                    i,D.labels{i},nnz(idx), ...
                    stateError,outputError, ...
                    totalStateError,totalOutputError, ...
                    energyError,energyClosure, ...
                    mismatch,outside,passed
                };

            end

            rows = [rows;modeRows];

            passedCount = sum(cell2mat(modeRows(:,15)));

            maxState = max(cell2mat(modeRows(:,7)));

            maxTotal = max(cell2mat(modeRows(:,9)));

            maxClosure = max(cell2mat(modeRows(:,12)));

            maxEnergy = max(cell2mat(modeRows(:,11)));

            outsideTotal = sum(cell2mat(modeRows(:,14)));

            summaryRows(end+1,:) = {
                d.Name,char(precision),char(variant), ...
                elapsed,Ncases,passedCount, ...
                maxState,maxTotal,maxClosure, ...
                maxEnergy,outsideTotal
            };

            fprintf('Execution time: %.6f s\n',elapsed);

            fprintf('Maximum CPU-GPU error: %.12e K\n', ...
                maxState);

            fprintf('Maximum total state error: %.12e K\n', ...
                maxTotal);

            fprintf('Maximum energy closure: %.12e\n', ...
                maxClosure);

            fprintf('Maximum energy trajectory error: %.12e\n', ...
                maxEnergy);

            fprintf('Threshold mismatches outside tolerance: %d\n', ...
                outsideTotal);

            fprintf('Passed cases: %d/%d\n', ...
                passedCount,Ncases);

        end

    end

end

%% Final results

results = cell2table(rows,'VariableNames',{
    'GPU','Precision','Variant','CaseID','Scenario', ...
    'Checkpoints','StateError_K','OutputError_K', ...
    'TotalStateError_K','TotalOutputError_K', ...
    'EnergyTrajectoryError','EnergyClosure', ...
    'ThresholdMismatches','OutsideTolerance','Passed'});

summary = cell2table(summaryRows,'VariableNames',{
    'GPU','Precision','Variant','Time_s', ...
    'Cases','PassedCases','MaxStateError_K', ...
    'MaxTotalStateError_K','MaxEnergyClosure', ...
    'MaxEnergyTrajectoryError','OutsideTolerance'});

fprintf('\n========== GPU DOMAIN SUMMARY ==========\n');

disp(summary);

failed = results(~results.Passed,:);

if ~isempty(failed)

    fprintf('\n========== FAILED CASES ==========\n');

    disp(failed);

end

save(outFile, ...
    'results','summary','failed', ...
    'P','stopRows','caseIDs','h', ...
    'Xcpu','Ycpu','Ecpu', ...
    'Xref','Yref','Eref','-v7.3');

writetable(results,fullfile(outDir, ...
    'uq_domain_gpu_results.csv'));

writetable(summary,fullfile(outDir, ...
    'uq_domain_gpu_summary.csv'));

fprintf('\nTOTAL PASSED: %d/%d\n', ...
    nnz(results.Passed),height(results));

fprintf('\nGPU DOMAIN VERIFICATION COMPLETED\n');

end
