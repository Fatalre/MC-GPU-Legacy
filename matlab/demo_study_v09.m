
clear;
clc;

rng(42,'twister');

N = 15000;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

P = [C,G];

model = model_rk4nine('fma');

opts.precision = 'double';
opts.batchSize = 15000;
opts.ptxThreads = 128;
opts.split = 0.72;

base = fileparts(pwd);

stamp = char(datetime('now', ...
    'Format','yyyyMMdd_HHmmss'));

jobID = ['study_' stamp];

opts.checkpointDir = fullfile( ...
    base,'checkpoints',jobID);

% Absolute accuracy requirement for this test model
tolerance = 1e-10;

[plan,calibration] = mc_autoplan( ...
    model,P,opts,tolerance);

save(fullfile(base,'results', ...
    [jobID '_plan.mat']), ...
    'plan','P','model');

[Y,stats,info] = mc_run( ...
    model,P,plan.options);

convergence = mc_convergence(Y, ...
    [200 1000 1500 5000 10000 N]);

writetable(calibration, ...
    fullfile(base,'results', ...
    [jobID '_calibration.csv']));

writetable(convergence, ...
    fullfile(base,'results', ...
    [jobID '_convergence.csv']));

save(fullfile(base,'results', ...
    [jobID '_results.mat']), ...
    'P','Y','stats','info', ...
    'plan','convergence');

disp(convergence(convergence.Output == 5,:));

fprintf('\nSELECTED BACKEND: %s\n',plan.backend);
fprintf('STUDY COMPLETED SUCCESSFULLY\n');

