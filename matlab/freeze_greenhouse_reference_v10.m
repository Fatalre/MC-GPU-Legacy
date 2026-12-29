function freeze_greenhouse_reference_v10(refRoot,modelNo)

validateattributes(modelNo,{'numeric'}, ...
    {'scalar','integer','>=',10,'<=',23});

sourceDir = fullfile(refRoot,'matlab');

modelFile = fullfile(sourceDir, ...
    'saved_models',sprintf('model_fast_manual %d.mat',modelNo));

assert(isfile(modelFile));

addpath(sourceDir,'-begin');

fprintf('\n========== ORIGINAL MODEL ==========\n');

S = load(modelFile,'nlgr','nlgr2','ze','zv');

m = S.nlgr;
mv = S.nlgr2;

assert(m.Order.nx == 9);
assert(m.Order.nu == 3);
assert(m.Order.ny == 6);

assert(numel(m.Parameters) == 31);
assert(numel(m.InitialStates) == 9);

assert(strcmp(char(m.FileName), ...
    'greenhouse_ode_7state_fixed'));

p = double([m.Parameters.Value]).';
pv = double([mv.Parameters.Value]).';

x0 = double([m.InitialStates.Value]).';
x0v = double([mv.InitialStates.Value]).';

assert(all(isfinite(p)));
assert(all(isfinite(x0)));
assert(all(isfinite(x0v)));

assert(isequal(p,pv), ...
    'Training and validation parameters differ.');

parameterNames = string({m.Parameters.Name}).';

expectedNames = [ ...
    "Cin";"UA";"kI";"hip"; ...
    "hig1";"hig2";"hig3";"hig4"; ...
    "Cpcm_m";"L_eff";"Tm";"dT"; ...
    "Cg1";"Cg2";"Cg3";"Cg4"; ...
    "hw1";"hw2";"hw3";"hw4"; ...
    "kg";"Q0";"tau_pcm";"alpha"; ...
    "kI_pcm";"tau_w";"Cfloor"; ...
    "UAf";"haf";"hfp";"kIf"];

assert(isequal(parameterNames,expectedNames), ...
    'Unexpected parameter order.');

parameterUnits = [ ...
    "J/K";"W/K";"W";"W/K"; ...
    "W/K";"W/K";"W/K";"W/K"; ...
    "J/K";"J";"degC";"K"; ...
    "J/K";"J/K";"J/K";"J/K"; ...
    "W/K";"W/K";"W/K";"W/K"; ...
    "W/K";"W/K";"s";"1"; ...
    "W";"s";"J/K"; ...
    "W/K";"W/K";"W/K";"W"];

lowerBounds = [m.Parameters.Minimum].';
upperBounds = [m.Parameters.Maximum].';
fixed = logical([m.Parameters.Fixed]).';

params = table( ...
    parameterNames,parameterUnits,p, ...
    lowerBounds,upperBounds,fixed, ...
    'VariableNames', ...
    {'Name','Unit','Value','Lower','Upper','Fixed'});

disp(params);

assert(all(p >= lowerBounds & p <= upperBounds));

positiveIdx = [1 9 12 13:16 23 26 27];

assert(all(p(positiveIdx) > 0));

assert(p(24) >= 0 && p(24) <= 1);

stateNames = [ ...
    "Tin";"Tpcm";"Tg1";"Tg2"; ...
    "Tg3";"Tg4";"Tpcm_s"; ...
    "Tw_in";"Tfloor"];

states = table(stateNames,x0,x0v, ...
    'VariableNames', ...
    {'State','InitialTrain','InitialValidation'});

fprintf('\n========== INITIAL STATES ==========\n');

disp(states);

fprintf('\n========== SOLVER ==========\n');

solverOptions = m.SimulationOptions;

disp(solverOptions);

Ue = double(S.ze.u);
Ye = double(S.ze.y);

Uv = double(S.zv.u);
Yv = double(S.zv.y);

TsTrain = S.ze.Ts;
TsValidation = S.zv.Ts;

interSampleTrain = S.ze.InterSample;
interSampleValidation = S.zv.InterSample;

assert(size(Ue,2) == 3);
assert(size(Ye,2) == 6);
assert(size(Uv,2) == 3);
assert(size(Yv,2) == 6);

assert(size(Ue,1) == size(Ye,1));
assert(size(Uv,1) == size(Yv,1));

assert(all(isfinite(Ue),'all'));
assert(all(isfinite(Ye),'all'));
assert(all(isfinite(Uv),'all'));
assert(all(isfinite(Yv),'all'));

fprintf('\n========== HISTORICAL DATA ==========\n');

fprintf('Training samples: %d\n',size(Ue,1));
fprintf('Validation samples: %d\n',size(Uv,1));

fprintf('Training Ts: %.6f s\n',TsTrain);
fprintf('Validation Ts: %.6f s\n',TsValidation);

disp(interSampleTrain);
disp(interSampleValidation);

inputNames = ["Tout";"I_normalized";"Tw_meas"];

outputNames = [ ...
    "Tin";"Tpcm_meas";"Tg1"; ...
    "Tg2";"Tg3";"Tg4"];

snapshotDir = fullfile(refRoot, ...
    sprintf('frozen_candidate%02d',modelNo));

if ~isfolder(snapshotDir)
    mkdir(snapshotDir);
end

output = fullfile(snapshotDir,'baseline_snapshot.mat');

assert(~isfile(output), ...
    'Frozen snapshot already exists.');

save(output, ...
    'p','x0','x0v', ...
    'params','states', ...
    'inputNames','outputNames', ...
    'Ue','Ye','Uv','Yv', ...
    'TsTrain','TsValidation', ...
    'interSampleTrain','interSampleValidation', ...
    'solverOptions','modelFile','modelNo', ...
    '-v7.3');

writetable(params, ...
    fullfile(snapshotDir,'parameters.csv'));

writetable(states, ...
    fullfile(snapshotDir,'initial_states.csv'));

fprintf('\nORIGINAL REFERENCE SNAPSHOT SAVED\n');

end
