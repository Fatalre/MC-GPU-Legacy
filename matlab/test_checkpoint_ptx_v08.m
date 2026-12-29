
clear;
clc;

rng(42,'twister');

N = 10000;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

P = [C,G];

model.kernel64 = @rk4nine;
model.kernel32 = @rk4nine_fp32;

model.nout = 9;
model.args64 = {20,45,60,1440};

model.args32 = { ...
    single(20),single(45),single(60),1440};

model = model_rk4nine('strict');
opts.backend = 'ptx';
opts.precision = 'double';
opts.batchSize = 2048;

base = fileparts(pwd);

opts.checkpointDir = tempname( ...
    fullfile(base,'checkpoints'));

opts.stopAfterBlocks = 2;

fprintf('\n========== SIMULATED INTERRUPTION ==========\n');

try

    mc_run(model,P,opts);

    error('Test failed: interruption not triggered.');

catch ME

    if strcmp(ME.identifier,'MCGPU:TestInterrupt')

        fprintf('Expected interruption detected.\n');

    else

        rethrow(ME);

    end

end

fprintf('\n========== RESUME ==========\n');

opts.stopAfterBlocks = Inf;

[Yresume,statsResume,infoResume] = mc_run(model,P,opts);

assert(infoResume.resumedBlocks == 2);
assert(infoResume.newBlocks == 3);

fprintf('\n========== REFERENCE ==========\n');

refOpts = opts;
refOpts.checkpointDir = '';
refOpts.backend = 'cpu';

[Yref,statsRef,infoRef] = mc_run(model,P,refOpts);

err = max(abs(Yresume-Yref),[],'all');

fprintf('Resume-reference error: %.12e K\n',err);

assert(err < 1e-10);

fprintf('\n========== INPUT MISMATCH TEST ==========\n');

Pbad = P;
Pbad(1,1) = Pbad(1,1)+1;

try

    mc_run(model,Pbad,opts);

    error('Test failed: modified input accepted.');

catch ME

    if strcmp(ME.identifier,'MCGPU:CheckpointMismatch')

        fprintf('Modified input correctly rejected.\n');

    else

        rethrow(ME);

    end

end

fprintf('\nRecovered blocks: %d\n',infoResume.resumedBlocks);
fprintf('New blocks: %d\n',infoResume.newBlocks);

fprintf('\nALL CHECKPOINT RECOVERY TESTS PASSED\n');

