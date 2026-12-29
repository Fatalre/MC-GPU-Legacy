
clear;
clc;

rng(42,'twister');

N = 15000;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

P = [C,G];

model = model_rk4nine('fma');

opts.backend = 'cpu';
opts.precision = 'double';
opts.batchSize = 4096;
opts.ptxThreads = 128;
opts.split = 0.72;

fprintf('\n========== CPU REFERENCE ==========\n');

[Yref,statsRef,infoRef] = mc_run(model,P,opts);

for backend = ["ptx","multiptx"]

    for precision = ["double","single"]

        opts.backend = char(backend);
        opts.precision = char(precision);

        fprintf('\n========== %s | %s ==========\n', ...
            backend,precision);

        [Y,stats,info] = mc_run(model,P,opts);

        err = max(abs(double(Y)-Yref),[],'all');

        fprintf('Reference error: %.12e K\n',err);

        if precision == "double"
            assert(err < 1e-10);
        else
            assert(err < 1e-3);
        end

    end
end

fprintf('\nALL DIRECT PTX ENGINE TESTS PASSED\n');

