function greenhouse_uq_spec_v10(refRoot)

outDir = fullfile(refRoot,'uq_candidate17');

R = load(fullfile(outDir,'physical_refinement.mat'));

S = load(fullfile(outDir,'solar_identification.mat'));

V = load(fullfile(outDir,'temporal_validation.mat'));

outFile = fullfile(outDir,'uq_specification.mat');

assert(~isfile(outFile), ...
    'UQ specification already exists.');

pNominal = R.p(:);
h = R.selectedStep;

assert(isfinite(h));

%% Conditional parameter scenarios

names = {
    'PCM_HeatCapacity'
    'PCM_LatentHeat'
    'PCM_PhaseTemperature'
    'PCM_SolarFactor'
    'UA_AirFactor'
    'UA_AirPCMFactor'
    'UA_AirSoilFactor'
    'UA_PCMSoilFactor'
    'UA_SoilAmbientFactor'
    'UA_WaterGravelFactor'
    'UA_GravelAirFactor'
};

groups = {
    9
    10
    11
    25
    2
    4
    29
    30
    28
    17:20
    5:8
};

transforms = {
    'multiply'
    'multiply'
    'add'
    'multiply'
    'multiply'
    'multiply'
    'multiply'
    'multiply'
    'multiply'
    'multiply'
    'multiply'
};

nominal = [
    1
    1
    0
    1
    ones(7,1)
];

lower = [
    0.9
    0.8
    -2
    0.8
    repmat(0.75,7,1)
];

upper = [
    1.1
    1.2
    2
    1
    repmat(1.25,7,1)
];

basis = {
    'Supporting Information: cp scenario +/-10%'
    'Supporting Information: latent scenario +/-20%'
    'Supporting Information: phase shift +/-2 K'
    'Solar scenario, capped at nominal geometric bound'
    'Conditional adaptation of UA +/-25%'
    'Conditional adaptation of UA +/-25%'
    'Conditional adaptation of UA +/-25%'
    'Conditional adaptation of UA +/-25%'
    'Conditional adaptation of UA +/-25%'
    'Common multiplier; conditional UA +/-25%'
    'Common multiplier; conditional UA +/-25%'
};

n = numel(names);

distribution = repmat({'uniform'},n,1);

specification = table( ...
    names,transforms,nominal,lower,upper, ...
    distribution,basis, ...
    'VariableNames',{
    'Variable','Transform','Nominal', ...
    'Lower','Upper','Distribution','Basis'});

assert(numel(groups)==n);
assert(all(lower<=nominal & nominal<=upper));

% Independence is a scenario assumption between groups.
% All parameters inside one group share a multiplier.

groupCorrelation = eye(n);

%% Parameter envelope

pLower = pNominal;
pUpper = pNominal;

for k = 1:n

    ids = groups{k};

    if strcmp(transforms{k},'multiply')

        pLower(ids) = pNominal(ids).*lower(k);
        pUpper(ids) = pNominal(ids).*upper(k);

    elseif strcmp(transforms{k},'add')

        pLower(ids) = pNominal(ids)+lower(k);
        pUpper(ids) = pNominal(ids)+upper(k);

    else

        error('Unknown transform.');

    end

end

assert(all(pLower<=pNominal));
assert(all(pUpper>=pNominal));

assert(pUpper(25)<=S.kMax+1e-10);

fprintf('\n========== CONDITIONAL UQ SPECIFICATION ==========\n');

fprintf('Random input groups: %d\n',n);

fprintf('Nominal RK4 step: %.6f s\n',h);

fprintf('Sampling performed: NO\n');

fprintf('Forcing histories: fixed\n');
fprintf('Initial conditions: fixed\n');

fprintf('Sensor uncertainty: not propagated in this scenario\n');

fprintf('Soil effective capacity: fixed nominal\n');

fprintf('Distributions: conditional scenarios\n');

disp(specification);

%% Nominal quantities of interest, Day 2

Z = R.Zref;
Y = R.Yref;

idx = V.idxHoldout(:);

start = idx(1);

Tair = Y(idx,1);
Tpcm = Y(idx,2);

deltaPCM = Z(idx,10)-Z(start,10);

deltaGravel = ...
    (Z(idx,3:6)-Z(start,3:6))*pNominal(13:16);

phase = Z(idx,7);

% Grid-based time estimate.
% Last observation is not extended beyond the record.

phaseDuration_h = sum( ...
    phase(1:end-1)>=35 & ...
    phase(1:end-1)<=40)*R.Ts/3600;

qoiNames = {
    'Air_Min'
    'Air_Max'
    'Air_Amplitude'
    'PCM_Max'
    'PCM_Max_NetHeat'
    'Gravel_Max_EnergyIncrease'
    'Gravel_Final_EnergyChange'
    'PhaseProxy_35to40_Duration'
};

qoiUnits = {
    'degC'
    'degC'
    'K'
    'degC'
    'kJ'
    'kJ'
    'kJ'
    'h'
};

qoiValues = [
    min(Tair)
    max(Tair)
    max(Tair)-min(Tair)
    max(Tpcm)
    max(deltaPCM)/1000
    max(deltaGravel)/1000
    deltaGravel(end)/1000
    phaseDuration_h
];

qoi = table(qoiNames,qoiUnits,qoiValues, ...
    'VariableNames',{'Quantity','Unit','NominalValue'});

fprintf('\n========== NOMINAL DAY 2 QOI ==========\n');

disp(qoi);

%% Save before any ensemble sampling

save(outFile, ...
    'pNominal','pLower','pUpper','h', ...
    'names','groups','transforms', ...
    'lower','upper','nominal','distribution', ...
    'basis','groupCorrelation','specification', ...
    'qoiNames','qoiUnits','qoiValues','qoi', ...
    '-v7.3');

writetable(specification,fullfile(outDir, ...
    'uq_parameter_specification.csv'));

writetable(qoi,fullfile(outDir, ...
    'uq_nominal_qoi.csv'));

fprintf('\nUQ SPECIFICATION COMPLETED\n');

end
