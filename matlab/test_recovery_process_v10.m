function test_recovery_process_v10(phase,folder)

rng(42,'twister');

N = 100000;
batchSize = 2048;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

P = [C,G];

model = model_rk4nine('strict');

opts.backend = 'ptx';
opts.precision = 'double';
opts.batchSize = batchSize;
opts.checkpointDir = folder;
opts.stopAfterBlocks = Inf;

switch phase

    case 'start'

        mc_run(model,P,opts);

    case 'resume'

        files = dir(fullfile(folder,'block_*.mat'));
        recovered = numel(files);

        assert(recovered > 0);
        assert(recovered < ceil(N/batchSize));

        [Y,~,info] = mc_run(model,P,opts);

        assert(info.resumedBlocks == recovered);

        assert(info.resumedBlocks + info.newBlocks ...
            == ceil(N/batchSize));

        refOpts = opts;
        refOpts.backend = 'cpu';
        refOpts.checkpointDir = '';

        [Yref,~,~] = mc_run(model,P,refOpts);

        err = max(abs(Y-Yref),[],'all');

        fprintf('\nRecovered blocks: %d\n', ...
            info.resumedBlocks);

        fprintf('New blocks: %d\n', ...
            info.newBlocks);

        fprintf('Reference error: %.12e K\n',err);

        assert(err < 1e-10);

        fprintf('\nPROCESS RECOVERY TEST PASSED\n');

    otherwise

        error('Unknown test phase.');

end

end
