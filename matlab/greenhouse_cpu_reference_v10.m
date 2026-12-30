function greenhouse_cpu_reference_v10(refRoot)

sourceDir = fullfile(refRoot,'matlab');

snapshotDir = fullfile(refRoot,'frozen_candidate17');

outDir = fullfile(refRoot,'cpu_reference_candidate17');

if ~isfolder(outDir)
    mkdir(outDir);
end

outFile = fullfile(outDir,'cpu_fp64_reference.mat');

assert(~isfile(outFile), ...
    'CPU reference already exists.');

addpath(sourceDir,'-begin');

F = load(fullfile(snapshotDir, ...
    'baseline_snapshot.mat'));

S = load(F.modelFile, ...
    'nlgr','nlgr2','ze','zv');

m = S.nlgr;
mv = S.nlgr2;

expectedODE = fullfile(sourceDir, ...
    'greenhouse_ode_7state_fixed.m');

assert(strcmp(which('greenhouse_ode_7state_fixed'), ...
    expectedODE));

assert(isequal([m.Parameters.Value].',F.p));

assert(isequal([mv.Parameters.Value].',F.p));

assert(isequal([m.InitialStates.Value].',F.x0));

assert(isequal([mv.InitialStates.Value].',F.x0v));

assert(isequal(S.ze.u,F.Ue));
assert(isequal(S.ze.y,F.Ye));

assert(isequal(S.zv.u,F.Uv));
assert(isequal(S.zv.y,F.Yv));

assert(strcmp(m.SimulationOptions.Solver,'ode15s'));

fprintf('\n========== CPU FP64 REFERENCE ==========\n');

disp(m.SimulationOptions);

%% Original historical simulation

fprintf('\n========== ORIGINAL TRAINING SIM ==========\n');

timer = tic;

Yoriginal = unpackOutput(sim(m,S.ze));

tOriginal = toc(timer);

%% Explicitly fixed initial conditions

trainOpts = simOptions('InitialCondition',F.x0);

validationOpts = simOptions('InitialCondition',F.x0v);

fprintf('\n========== FIXED TRAINING SIM ==========\n');

timer = tic;

Ytrain = unpackOutput(sim(m,S.ze,trainOpts));

tTrain = toc(timer);

fprintf('\n========== FIXED VALIDATION SIM ==========\n');

timer = tic;

Yvalidation = unpackOutput( ...
    sim(mv,S.zv,validationOpts));

tValidation = toc(timer);

%% Reproducibility

fprintf('\n========== REPEAT SIMULATION ==========\n');

Yrepeat = unpackOutput(sim(m,S.ze,trainOpts));

assert(isequal(size(Ytrain),size(F.Ye)));

assert(isequal(size(Yoriginal),size(F.Ye)));

assert(isequal(size(Yvalidation),size(F.Yv)));

assert(isa(Ytrain,'double'));
assert(isa(Yvalidation,'double'));

assert(all(isfinite(Yoriginal),'all'));
assert(all(isfinite(Ytrain),'all'));
assert(all(isfinite(Yvalidation),'all'));

repeatError = max(abs(Ytrain-Yrepeat),[],'all');

originalError = max(abs(Ytrain-Yoriginal),[],'all');

fprintf('Original simulation: %.6f s\n',tOriginal);
fprintf('Training simulation: %.6f s\n',tTrain);
fprintf('Validation simulation: %.6f s\n',tValidation);

fprintf('Repeated simulation difference: %.12e K\n', ...
    repeatError);

fprintf('Default-fixed IC difference: %.12e K\n', ...
    originalError);

assert(repeatError < 1e-10, ...
    'CPU reproducibility check failed.');

%% Historical observations comparison

errTrain = Ytrain-F.Ye;

errValidation = Yvalidation-F.Yv;

RMSEtrain = sqrt(mean(errTrain.^2,1)).';
RMSEvalidation = sqrt(mean(errValidation.^2,1)).';

MAEtrain = mean(abs(errTrain),1).';
MAEvalidation = mean(abs(errValidation),1).';

MaxTrain = max(abs(errTrain),[],1).';
MaxValidation = max(abs(errValidation),[],1).';

metrics = table( ...
    F.outputNames, ...
    RMSEtrain,RMSEvalidation, ...
    MAEtrain,MAEvalidation, ...
    MaxTrain,MaxValidation, ...
    'VariableNames',{ ...
    'Output','RMSE_Train_K', ...
    'RMSE_Validation_K','MAE_Train_K', ...
    'MAE_Validation_K','Max_Train_K', ...
    'Max_Validation_K'});

fprintf('\n========== HISTORICAL METRICS ==========\n');

disp(metrics);

%% Nominal historical simulation time

tTrain_s = (0:size(Ytrain,1)-1).' * F.TsTrain;

tValidation_s = ...
    (0:size(Yvalidation,1)-1).' * F.TsValidation;

%% Save numerical reference

save(outFile, ...
    'Yoriginal','Ytrain','Yvalidation', ...
    'Yrepeat','metrics', ...
    'tTrain_s','tValidation_s', ...
    'tOriginal','tTrain','tValidation', ...
    'repeatError','originalError', ...
    '-v7.3');

writetable(metrics,fullfile(outDir, ...
    'cpu_fp64_metrics.csv'));

trainTable = array2table( ...
    [tTrain_s,F.Ue,F.Ye,Ytrain], ...
    'VariableNames',{ ...
    'Time_s','Tout','I','Tw', ...
    'Exp_Tin','Exp_Tpcm','Exp_Tg1', ...
    'Exp_Tg2','Exp_Tg3','Exp_Tg4', ...
    'Sim_Tin','Sim_Tpcm','Sim_Tg1', ...
    'Sim_Tg2','Sim_Tg3','Sim_Tg4'});

writetable(trainTable,fullfile(outDir, ...
    'cpu_fp64_training.csv'));

validationTable = array2table( ...
    [tValidation_s,F.Uv,F.Yv,Yvalidation], ...
    'VariableNames',trainTable.Properties.VariableNames);

writetable(validationTable,fullfile(outDir, ...
    'cpu_fp64_validation.csv'));

fprintf('\nCPU FP64 REFERENCE COMPLETED\n');

end

function Y = unpackOutput(out)

if isa(out,'iddata')
    Y = out.y;
else
    Y = out;
end

end
