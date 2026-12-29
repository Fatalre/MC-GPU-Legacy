
clear;
clc;

rng(42,'twister');

N = 15000;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

P = [C,G];

model = struct();

model.kernel64 = @rk4nine;
model.kernel32 = @rk4nine_fp32;

model.nout = 9;

model.args64 = {20,45,60,1440};

model.args32 = { ...
    single(20),single(45),single(60),1440};

opts = struct();

opts.batchSize = 4096;
opts.backend = 'cpu';
opts.precision = 'double';

fprintf('\n========== CPU FP64 ==========\n');

[Yref,statsRef,infoRef] = mc_run(model,P,opts);

opts.backend = 'gpu';

fprintf('\n========== GPU FP64 ==========\n');

[Y64,stats64,info64] = mc_run(model,P,opts);

assert(max(abs(Yref-Y64),[],'all') < 1e-10);

opts.precision = 'single';

fprintf('\n========== GPU FP32 ==========\n');

[Y32,stats32,info32] = mc_run(model,P,opts);

assert(max(abs(Yref-double(Y32)),[],'all') < 1e-3);

opts.backend = 'multigpu';
opts.precision = 'double';

fprintf('\n========== MULTI-GPU FP64 ==========\n');

[Ymulti64,statsMulti64,infoMulti64] = ...
    mc_run(model,P,opts);

assert(max(abs(Yref-Ymulti64),[],'all') < 1e-10);

opts.precision = 'single';

fprintf('\n========== MULTI-GPU FP32 ==========\n');

[Ymulti32,statsMulti32,infoMulti32] = ...
    mc_run(model,P,opts);

assert(max(abs(Yref-double(Ymulti32)),[],'all') < 1e-3);

assert(max(abs(double(Y32)-double(Ymulti32)), ...
    [],'all') < 1e-6);

disp(statsMulti32);

fprintf('\nALL MC-GPU ENGINE TESTS PASSED\n');

save('../results/mc_run_v05_test.mat', ...
    'statsRef','stats64','stats32', ...
    'statsMulti64','statsMulti32', ...
    'infoRef','info64','info32', ...
    'infoMulti64','infoMulti32');

