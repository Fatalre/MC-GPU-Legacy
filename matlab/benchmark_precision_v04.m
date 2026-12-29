
function benchmark_precision_v04

clc;
rng(42,'twister');

fprintf('MC-GPU Legacy v0.4.0\n');
fprintf('FP32 versus FP64 Benchmark\n\n');

sizes = [100000 1000000];

dt = 60;
steps = 1440;
T0 = 20;
Tenv = 45;

A = diag(-2*ones(9,1));
A = A + diag(ones(8,1),1);
A = A + diag(ones(8,1),-1);

[V,D] = eig(A);

u0 = (T0 + ((1:9)-5)*0.5 - Tenv).';

rows = {};

for N = sizes

    fprintf('\n========== N = %d ==========\n',N);

    C = 20000 + 30000*rand(N,1);
    G = 4 + 8*rand(N,1);

    E = exp((G./C)*(dt*steps*diag(D).'));
    B = V.'*u0;

    Tref = Tenv + (E.*B.')*V.';

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        fprintf('\nGPU: %s\n',d.Name);

        f64 = @() runKernel(@rk4nine, ...
            C,G,T0,Tenv,dt,steps);

        f32 = @() runKernel(@rk4nine_fp32, ...
            single(C),single(G),single(T0), ...
            single(Tenv),single(dt),steps);

        [T64,t64] = measure(f64);
        [T32,t32] = measure(f32);

        assert(isa(T64,'double'));
        assert(isa(T32,'single'));

        T32d = double(T32);

        error64 = max(abs(T64-Tref),[],'all');
        error32 = max(abs(T32d-Tref),[],'all');
        difference = max(abs(T32d-T64),[],'all');

        meanError = max(abs(mean(T32d)-mean(T64)));
        stdError = max(abs(std(T32d)-std(T64)));

        S64 = sort(T64,1);
        S32 = sort(T32d,1);

        idx = max(1,ceil([0.025 0.975]*N));

        quantileError = max(abs( ...
            S32(idx,:)-S64(idx,:)),[],'all');

        speedup = t64/t32;

        pass32 = error32 < 1e-3;

        fprintf('FP64 time: %.6f s\n',t64);
        fprintf('FP32 time: %.6f s\n',t32);
        fprintf('FP32 speedup: %.3fx\n',speedup);

        fprintf('FP64 analytical error: %.12e K\n',error64);
        fprintf('FP32 analytical error: %.12e K\n',error32);
        fprintf('FP32-FP64 difference: %.12e K\n',difference);

        fprintf('Mean error: %.12e K\n',meanError);
        fprintf('STD error: %.12e K\n',stdError);
        fprintf('Quantile error: %.12e K\n',quantileError);

        fprintf('FP32 accuracy test: %d\n',pass32);

        assert(error64 < 1e-5);

        rows(end+1,:) = { ...
            N,char(d.Name),t64,t32,speedup, ...
            error64,error32,difference, ...
            meanError,stdError,quantileError,pass32};

        clear T64 T32 T32d S64 S32;

    end
end

results = cell2table(rows,'VariableNames',{ ...
    'N','GPU','FP64_s','FP32_s','Speedup_FP32', ...
    'FP64_Error_K','FP32_Error_K','FP32_FP64_Error_K', ...
    'Mean_Error_K','STD_Error_K','Quantile_Error_K', ...
    'FP32_Accuracy_Pass'});

disp(results);

base = fileparts(fileparts(mfilename('fullpath')));

writetable(results,fullfile(base, ...
    'results','benchmark_precision.csv'));

save(fullfile(base,'results', ...
    'benchmark_precision.mat'),'results');

fprintf('\nPRECISION BENCHMARK COMPLETED\n');

end


function T = runKernel(kernel,C,G,T0,Tenv,dt,steps)

out = cell(1,9);

[out{:}] = arrayfun(kernel, ...
    gpuArray(C),gpuArray(G),T0,Tenv,dt,steps);

T = gather([out{:}]);

end


function [T,elapsed] = measure(fun)

T = fun();

times = zeros(1,3);

for r = 1:3
    tic;
    T = fun();
    times(r) = toc;
end

elapsed = median(times);

end

