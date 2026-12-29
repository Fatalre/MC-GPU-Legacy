function benchmark_greenhouse_fma_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

R = load(fullfile(refRoot, ...
    'numerical_candidate17','numerical_results.mat'));

V = load(fullfile(refRoot,'gpu_candidate17', ...
    'gpu_fp64_trajectory_verification.mat'));

B = load(fullfile(refRoot,'gpu_candidate17', ...
    'benchmark_greenhouse_fp32.mat'));

h = R.selectedStep;
repeats = 3;

cases = {
    'Train',F.Ue,F.x0,F.TsTrain;
    'Validation',F.Uv,F.x0v,F.TsValidation
};

rows = {};
raw = {};

for c = 1:2

    caseName = cases{c,1};
    U = cases{c,2};
    x0 = cases{c,3};
    Ts = cases{c,4};

    n = size(U,1);

    fprintf('\n========== %s ==========\n',caseName);

    for workload = 1:2

        if workload == 1

            workloadName = 'Trajectory';

            P = repelem(V.P,n,1);

            stopRows = repmat((1:n).',size(V.P,1),1);

            Xcpu = V.trajectories{c}.Xcpu;
            Ycpu = V.trajectories{c}.Ycpu;

        else

            workloadName = 'Ensemble';

            P = B.P;

            stopRows = repmat(n,size(P,1),1);

            [Xcpu,Ycpu] = greenhouse_rk4_cpu64( ...
                P,U,x0,Ts,h);

        end

        N = size(P,1);

        for deviceID = 1:gpuDeviceCount

            d = gpuDevice(deviceID);

            fprintf('\n========== %s | %s ==========\n', ...
                d.Name,workloadName);

            fprintf('Kernel realizations: %d\n',N);

            [Xref,Yref,Eref] = ...
                greenhouse_rk4_gpu64_energy( ...
                P,U,x0,Ts,h,stopRows);

            assert(max(abs(Xref-Xcpu),[],'all')<=1e-9);

            assert(max(abs(Yref-Ycpu),[],'all')<=1e-9);

            if workload == 1

                scale = repelem( ...
                    max(1,abs(Eref(n:n:end,3))),n,1);

            else

                scale = max(1,abs(Eref(:,3)));

            end

            closureRef = closure(Xref,Eref,P,x0,scale);

            assert(closureRef<=1e-8);

            for precision = ["double","single"]

                if precision=="double"

                    toleranceT = 1e-9;
                    toleranceE = 1e-8;

                else

                    toleranceT = 0.005;
                    toleranceE = 1e-3;

                end

                [tStrict,Xstrict,Ystrict,Estrict] = measure( ...
                    @() greenhouse_rk4_ptx( ...
                    P,U,x0,Ts,h,precision, ...
                    'strict',stopRows),repeats);

                [tFMA,Xfma,Yfma,Efma] = measure( ...
                    @() greenhouse_rk4_ptx( ...
                    P,U,x0,Ts,h,precision, ...
                    'fma',stopRows),repeats);

                assert(strcmp(class(Xstrict),char(precision)));
                assert(strcmp(class(Xfma),char(precision)));

                Xstrict = double(Xstrict);
                Ystrict = double(Ystrict);
                Estrict = double(Estrict);

                Xfma = double(Xfma);
                Yfma = double(Yfma);
                Efma = double(Efma);

                % Account for effective parameter precision

                Peffective = double(cast(P,precision));

                xEffective = double(cast(x0,precision));

                strictClosure = closure( ...
                    Xstrict,Estrict,Peffective, ...
                    xEffective,scale);

                fmaClosure = closure( ...
                    Xfma,Efma,Peffective, ...
                    xEffective,scale);

                strictError = max([
                    max(abs(Xstrict-Xcpu),[],'all')
                    max(abs(Ystrict-Ycpu),[],'all')
                ]);

                fmaError = max([
                    max(abs(Xfma-Xcpu),[],'all')
                    max(abs(Yfma-Ycpu),[],'all')
                ]);

                fmaStateError = max( ...
                    abs(Xfma-Xstrict),[],'all');

                fmaOutputError = max( ...
                    abs(Yfma-Ystrict),[],'all');

                strictEnergyError = max( ...
                    abs(Estrict-Eref)./scale,[],'all');

                fmaEnergyError = max( ...
                    abs(Efma-Eref)./scale,[],'all');

                fmaEnergyDifference = max( ...
                    abs(Efma-Estrict)./scale,[],'all');

                %% Phase-threshold classification

                melting = P(:,11);

                phaseStrict = Xstrict(:,7)>=melting;

                phaseFMA = Xfma(:,7)>=melting;

                phaseMismatch = nnz(phaseStrict~=phaseFMA);

                phaseOutside = nnz( ...
                    (phaseStrict~=phaseFMA) & ...
                    abs(Xstrict(:,7)-melting)>toleranceT);

                phaseRef = Xcpu(:,7)>=melting;

                refOutside = nnz( ...
                    ((phaseStrict~=phaseRef) | ...
                     (phaseFMA~=phaseRef)) & ...
                    abs(Xcpu(:,7)-melting)>toleranceT);

                %% Ensemble statistics

                if workload == 2

                    meanError = max(abs( ...
                        mean(Yfma,1)-mean(Ystrict,1)));

                    stdError = max(abs( ...
                        std(Yfma,0,1)-std(Ystrict,0,1)));

                    quantileError = max(abs( ...
                        prctile(Yfma,[2.5 50 97.5],1) - ...
                        prctile(Ystrict,[2.5 50 97.5],1)), ...
                        [],'all');

                    threshold = median(Xcpu(:,7));

                    decisionStrict = Xstrict(:,7)>=threshold;

                    decisionFMA = Xfma(:,7)>=threshold;

                    stressMismatch = nnz( ...
                        decisionStrict~=decisionFMA);

                    stressOutside = nnz( ...
                        (decisionStrict~=decisionFMA) & ...
                        abs(Xstrict(:,7)-threshold)>toleranceT);

                    statsPassed = ...
                        meanError<=toleranceT && ...
                        stdError<=toleranceT && ...
                        quantileError<=toleranceT && ...
                        stressOutside==0;

                else

                    meanError = NaN;
                    stdError = NaN;
                    quantileError = NaN;

                    stressMismatch = NaN;
                    stressOutside = NaN;

                    statsPassed = true;

                end

                passed = ...
                    strictError<=toleranceT && ...
                    fmaError<=toleranceT && ...
                    fmaStateError<=toleranceT && ...
                    fmaOutputError<=toleranceT && ...
                    strictClosure<=toleranceE && ...
                    fmaClosure<=toleranceE && ...
                    strictEnergyError<=toleranceE && ...
                    fmaEnergyError<=toleranceE && ...
                    fmaEnergyDifference<=toleranceE && ...
                    phaseOutside==0 && ...
                    refOutside==0 && ...
                    statsPassed;

                speedup = tStrict/tFMA;

                fprintf('\nPrecision: %s\n',precision);

                fprintf('Strict time: %.6f s\n',tStrict);

                fprintf('FMA time: %.6f s\n',tFMA);

                fprintf('FMA speedup: %.3fx\n',speedup);

                fprintf('Strict vs CPU: %.12e K\n', ...
                    strictError);

                fprintf('FMA vs CPU: %.12e K\n', ...
                    fmaError);

                fprintf('FMA-strict states: %.12e K\n', ...
                    fmaStateError);

                fprintf('FMA-strict outputs: %.12e K\n', ...
                    fmaOutputError);

                fprintf('Strict relative closure: %.12e\n', ...
                    strictClosure);

                fprintf('FMA relative closure: %.12e\n', ...
                    fmaClosure);

                fprintf('FMA-strict energy difference: %.12e\n', ...
                    fmaEnergyDifference);

                fprintf('Mean difference: %.12e K\n',meanError);

                fprintf('STD difference: %.12e K\n',stdError);

                fprintf('Quantile difference: %.12e K\n', ...
                    quantileError);

                fprintf('Phase mismatches: %d\n',phaseMismatch);

                fprintf('Phase mismatches outside band: %d\n', ...
                    phaseOutside);

                fprintf('Stress mismatches: %g\n',stressMismatch);

                fprintf('FMA accuracy test: %d\n',passed);

                rows(end+1,:) = {
                    caseName,char(d.Name),workloadName, ...
                    char(precision),N,tStrict,tFMA,speedup, ...
                    strictError,fmaError,fmaStateError, ...
                    fmaOutputError,strictClosure,fmaClosure, ...
                    strictEnergyError,fmaEnergyError, ...
                    fmaEnergyDifference,meanError,stdError, ...
                    quantileError,phaseMismatch,phaseOutside, ...
                    refOutside,stressMismatch,stressOutside, ...
                    passed};

                raw{end+1,1} = struct( ...
                    'Case',caseName, ...
                    'GPU',char(d.Name), ...
                    'Workload',workloadName, ...
                    'Precision',char(precision), ...
                    'Xstrict',Xstrict,'Ystrict',Ystrict, ...
                    'Estrict',Estrict,'Xfma',Xfma, ...
                    'Yfma',Yfma,'Efma',Efma);

            end

        end

    end

end

results = cell2table(rows,'VariableNames',{
    'Case','GPU','Workload','Precision','N', ...
    'Strict_s','FMA_s','FMA_Speedup', ...
    'Strict_CPU_Error_K','FMA_CPU_Error_K', ...
    'FMA_State_Difference_K','FMA_Output_Difference_K', ...
    'Strict_Closure','FMA_Closure', ...
    'Strict_Energy_Error','FMA_Energy_Error', ...
    'FMA_Energy_Difference','Mean_Difference_K', ...
    'STD_Difference_K','Quantile_Difference_K', ...
    'Phase_Mismatches','Phase_Outside_Band', ...
    'Reference_Outside_Band','Stress_Mismatches', ...
    'Stress_Outside_Band','Passed'});

disp(results);

fprintf('\n========== ENSEMBLE PERFORMANCE ==========\n');

idx = strcmp(results.Workload,'Ensemble');

disp(results(idx,{
    'Case','GPU','Precision','N', ...
    'Strict_s','FMA_s','FMA_Speedup', ...
    'FMA_State_Difference_K','Passed'}));

outDir = fullfile(refRoot,'gpu_candidate17');

writetable(results,fullfile(outDir, ...
    'benchmark_greenhouse_fma.csv'));

save(fullfile(outDir,'benchmark_greenhouse_fma.mat'), ...
    'results','raw','h','repeats','-v7.3');

assert(all(results.Passed), ...
    'FMA acceptance criteria failed.');

fprintf('\nALL GREENHOUSE FMA TESTS PASSED\n');

end


function r = closure(X,E,P,x0,scale)

stateIdx = [1 3 4 5 6 9];

capacityIdx = [1 13 14 15 16 27];

x0 = x0(:).';

delta = X(:,stateIdx)-x0(stateIdx);

sensible = sum(delta.*P(:,capacityIdx),2);

residual = sensible+E(:,1)-E(:,2);

r = max(abs(residual)./scale);

end


function [seconds,X,Y,E] = measure(fun,repeats)

[X,Y,E] = fun();

times = zeros(repeats,1);

for j = 1:repeats

    timer = tic;

    [X,Y,E] = fun();

    times(j) = toc(timer);

end

seconds = median(times);

end
