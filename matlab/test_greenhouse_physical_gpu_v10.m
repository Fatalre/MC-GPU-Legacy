function test_greenhouse_physical_gpu_v10(refRoot)

outDir = fullfile(refRoot,'uq_candidate17');

R = load(fullfile(outDir,'physical_refinement.mat'));

outFile = fullfile(outDir,'physical_gpu_verification.mat');

assert(~isfile(outFile), ...
    'Physical GPU verification already exists.');

p = R.p(:);

U = R.U;
x0 = R.x0(:);
Ts = R.Ts;
h = R.selectedStep;

assert(isfinite(h));

N = size(U,1);

stepID = find(R.stepSizes==h,1);

assert(~isempty(stepID));

cpu = R.trajectories{stepID};

%% Select trajectory checkpoints

stopRows = [1:60:N,8640,8641,N].';

for j = 1:9

    [~,imin] = min(R.Zref(:,j));
    [~,imax] = max(R.Zref(:,j));

    stopRows = [stopRows;imin;imax];

end

phaseThresholds = [35 37.5 40];

for threshold = phaseThresholds

    v = R.Zref(:,7)-threshold;

    crossings = find( ...
        (v(1:end-1)<=0 & v(2:end)>0) | ...
        (v(1:end-1)>=0 & v(2:end)<0));

    [~,nearest] = min(abs(v));

    stopRows = [
        stopRows
        crossings-1
        crossings
        crossings+1
        crossings+2
        nearest
    ];

end

stopRows = unique(stopRows);

stopRows = stopRows( ...
    stopRows>=1 & stopRows<=N);

P = repmat(p.',numel(stopRows),1);

%% Reference trajectories

Xcpu = cpu.Z(stopRows,1:9);
Ycpu = cpu.Y(stopRows,:);
Ecpu = cpu.Z(stopRows,10:12);

Xref = R.Zref(stopRows,1:9);
Yref = R.Yref(stopRows,:);
Eref = R.Zref(stopRows,10:12);

energyScale = max( ...
    1,max(abs(R.Zref(:,10:12)),[],1));

fprintf('\n========== PHYSICAL GPU VERIFICATION ==========\n');

fprintf('RK4 step: %.6f s\n',h);
fprintf('Full historical observations: %d\n',N);
fprintf('Trajectory checkpoints: %d\n',numel(stopRows));

fprintf('Available GPUs: %d\n',gpuDeviceCount);

assert(gpuDeviceCount>=2);

%% Backend comparisons

rows = {};
raw = {};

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

            finite = all(isfinite(X),'all') && ...
                all(isfinite(Y),'all') && ...
                all(isfinite(E),'all');

            if finite

                stateError = max(abs(X-Xcpu),[],'all');
                outputError = max(abs(Y-Ycpu),[],'all');

                totalStateError = max( ...
                    abs(X-Xref),[],'all');

                totalOutputError = max( ...
                    abs(Y-Yref),[],'all');

                energyError = max( ...
                    abs(E-Eref)./energyScale,[],'all');

                if precision=="single"

                    pCalc = double(single(p));
                    x0Calc = double(single(x0));

                else

                    pCalc = p;
                    x0Calc = x0;

                end

                closure = energyClosure( ...
                    X,E,pCalc,x0Calc);

            else

                stateError = Inf;
                outputError = Inf;
                totalStateError = Inf;
                totalOutputError = Inf;
                energyError = Inf;
                closure = Inf;

            end

            %% Phase-threshold consistency

            mismatches = 0;
            outsideTolerance = 0;

            for threshold = phaseThresholds

                % State 7 is the phase-temperature proxy

                a = Xcpu(:,7)>=threshold;
                b = X(:,7)>=threshold;

                mismatch = a~=b;

                nearThreshold = ...
                    abs(Xcpu(:,7)-threshold)<=0.005;

                mismatches = mismatches+nnz(mismatch);

                outsideTolerance = outsideTolerance+ ...
                    nnz(mismatch & ~nearThreshold);

            end

            if precision=="double"

                precisionTolerance = 1e-9;

            else

                precisionTolerance = 0.005;

            end

            passed = finite && ...
                stateError<=precisionTolerance && ...
                outputError<=precisionTolerance && ...
                totalStateError<=0.01 && ...
                totalOutputError<=0.01 && ...
                energyError<=1e-3 && ...
                closure<=1e-3 && ...
                outsideTolerance==0;

            fprintf('Execution time: %.6f s\n',elapsed);

            fprintf('State error vs CPU RK4: %.12e K\n', ...
                stateError);

            fprintf('Output error vs CPU RK4: %.12e K\n', ...
                outputError);

            fprintf('Total state error: %.12e K\n', ...
                totalStateError);

            fprintf('Total output error: %.12e K\n', ...
                totalOutputError);

            fprintf('Energy trajectory error: %.12e\n', ...
                energyError);

            fprintf('Relative energy closure: %.12e\n', ...
                closure);

            fprintf('Threshold mismatches: %d\n',mismatches);

            fprintf('Outside tolerance: %d\n', ...
                outsideTolerance);

            fprintf('Passed: %d\n',passed);

            rows(end+1,:) = {
                d.Name,char(precision),char(variant), ...
                elapsed,stateError,outputError, ...
                totalStateError,totalOutputError, ...
                energyError,closure, ...
                mismatches,outsideTolerance,passed
            };

            raw{end+1,1} = struct( ...
                'GPU',d.Name, ...
                'Precision',char(precision), ...
                'Variant',char(variant), ...
                'X',X,'Y',Y,'E',E);

        end

    end

end

results = cell2table(rows,'VariableNames',{
    'GPU','Precision','Variant','ExecutionTime_s', ...
    'StateError_K','OutputError_K', ...
    'TotalStateError_K','TotalOutputError_K', ...
    'EnergyError','EnergyClosure', ...
    'ThresholdMismatches','OutsideTolerance','Passed'});

fprintf('\n========== GPU RESULTS ==========\n');

disp(results);

%% Preserve results, including failed variants

save(outFile, ...
    'p','x0','h','Ts','stopRows', ...
    'Xcpu','Ycpu','Ecpu', ...
    'Xref','Yref','Eref', ...
    'results','raw','-v7.3');

writetable(results,fullfile(outDir, ...
    'physical_gpu_verification.csv'));

fprintf('\nPassed configurations: %d / %d\n', ...
    nnz(results.Passed),height(results));

fprintf('\nPHYSICAL GPU VERIFICATION COMPLETED\n');

end


function relativeError = energyClosure(X,E,p,x0)

Eair = p(1)*(X(:,1)-x0(1));

Egravel = ...
    (X(:,3:6)-x0(3:6).')*p(13:16);

Efloor = p(27)*(X(:,9)-x0(9));

residual = Eair+Egravel+Efloor+E(:,1)-E(:,2);

relativeError = max( ...
    abs(residual)./max(1,E(:,3)));

end
