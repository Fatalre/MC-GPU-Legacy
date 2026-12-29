
function benchmark_ptx_v073(N)

if nargin == 0
    N = 100000;
end

clc;
rng(42,'twister');

fprintf('MC-GPU Legacy v0.7.3\n');
fprintf('Direct CUDA PTX benchmark\n');
fprintf('Samples: %d\n\n',N);

base = fileparts(fileparts(mfilename('fullpath')));

dt = 60;
steps = 1440;
T0 = 20;
Tenv = 45;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

P = [C,G];

rows = {};

for k = 1:gpuDeviceCount

    d = gpuDevice(k);

    fprintf('\n========== %s ==========\n',d.Name);

    for precision = ["double","single"]

        fprintf('\nPrecision: %s\n',precision);

        if precision == "single"

            proto = ['const float *, float *, ' ...
                'int, float, int, float, float'];

            entry = 'mc_solve9_fp32';
            tolerance = 1e-3;

        else

            proto = ['const double *, double *, ' ...
                'int, double, int, double, double'];

            entry = 'mc_solve9_fp64';
            tolerance = 1e-10;

        end

        baseline = @() runMatlab( ...
            P,T0,Tenv,dt,steps,precision);

        [Tmat,tMat] = measure(baseline);

        fprintf('MATLAB GPU baseline: %.6f s\n',tMat);

        for variant = ["strict","fma"]

            ptx = fullfile(base,'bin', ...
                ['mc_cuda9_' char(variant) '.ptx']);

            kern = parallel.gpu.CUDAKernel( ...
                ptx,proto,entry);

            for threads = [64 128 256]

                kern.ThreadBlockSize = [threads 1 1];

                kern.GridSize = [ceil(N/threads) 1 1];

                fun = @() runPTX( ...
                    kern,P,T0,Tenv,dt,steps,precision);

                [Tptx,tPTX] = measure(fun);

                err = max(abs( ...
                    double(Tptx)-double(Tmat)),[],'all');

                speedup = tMat/tPTX;

                fprintf(['%s | Threads: %d | ' ...
                    'Time: %.6f s | Speedup: %.3fx | ' ...
                    'Error: %.12e K\n'], ...
                    variant,threads,tPTX,speedup,err);

                passed = err < tolerance;

                rows(end+1,:) = { ...
                    N,char(d.Name),char(precision), ...
                    char(variant),threads,tMat,tPTX, ...
                    speedup,err,passed};

            end

            clear fun kern;

        end
    end
end

results = cell2table(rows,'VariableNames',{ ...
    'N','GPU','Precision','Variant','Threads', ...
    'MATLAB_s','PTX_s','Speedup','Error_K','Passed'});

disp(results);

valid = results(results.Passed,:);

valid = sortrows(valid,'Speedup','descend');

disp('========== BEST VALID CONFIGURATIONS ==========');

disp(valid(1:min(10,height(valid)),:));

stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));

writetable(results,fullfile(base,'results', ...
    ['benchmark_ptx_' stamp '.csv']));

save(fullfile(base,'results', ...
    ['benchmark_ptx_' stamp '.mat']),'results');

fprintf('\nPTX BENCHMARK COMPLETED\n');

end


function Y = runPTX(kern,P,T0,Tenv,dt,steps,precision)

p = char(precision);

N = size(P,1);

Pg = gpuArray(cast(P,p));

out = gpuArray.zeros(N,9,p);

Yg = feval(kern, ...
    Pg,out,int32(N), ...
    cast(dt,p),int32(steps), ...
    cast(T0,p),cast(Tenv,p));

Y = gather(Yg);

end


function Y = runMatlab(P,T0,Tenv,dt,steps,precision)

out = cell(1,9);

if precision == "single"

    [out{:}] = arrayfun(@rk4nine_fp32, ...
        gpuArray(single(P(:,1))), ...
        gpuArray(single(P(:,2))), ...
        single(T0),single(Tenv),single(dt),steps);

else

    [out{:}] = arrayfun(@rk4nine, ...
        gpuArray(P(:,1)),gpuArray(P(:,2)), ...
        T0,Tenv,dt,steps);

end

Y = gather([out{:}]);

end


function [Y,elapsed] = measure(fun)

Y = fun();

times = zeros(1,3);

for r = 1:3
    tic;
    Y = fun();
    times(r) = toc;
end

elapsed = median(times);

end

