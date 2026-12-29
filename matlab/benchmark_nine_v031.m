
function benchmark_nine_v031(sizes)

if nargin == 0
    sizes = [1500 10000 100000];
end

clc;
rng(42,'twister');

fprintf('MC-GPU Legacy v0.3.1\n');
fprintf('Nine-state Multi-GPU Benchmark\n\n');

dt = 60;
steps = 1440;
T0 = 20;
Tenv = 45;
repeats = 3;

pool = parpool('Processes',2);
cleanup = onCleanup(@() delete(pool));

spmd
    dev = gpuDevice(spmdIndex);
    fprintf('Worker %d: %s\n',spmdIndex,dev.Name);
    warm = runGPU(30000,8,T0,Tenv,dt,steps);
end

A = diag(-2*ones(9,1));
A = A + diag(ones(8,1),1);
A = A + diag(ones(8,1),-1);

[V,D] = eig(A);

u0 = (T0 + ((1:9)-5)*0.5 - Tenv).';

rows = {};

base = fileparts(fileparts(mfilename('fullpath')));
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));

csvFile = fullfile(base,'results', ...
    ['benchmark_nine_' stamp '.csv']);

matFile = fullfile(base,'results', ...
    ['benchmark_nine_' stamp '.mat']);

for N = sizes

    fprintf('\n========== N = %d ==========\n',N);

    C = 20000 + 30000*rand(N,1);
    G = 4 + 8*rand(N,1);

    E = exp((G./C)*(dt*steps*diag(D).'));
    B = V.'*u0;
    Tref = Tenv + (E.*B.')*V.';

    cpuFun = @() runCPU(C,G,T0,Tenv,dt,steps);

    [Tcpu,tCPU] = measure(cpuFun,repeats);

    err = max(abs(Tcpu-Tref),[],'all');

    fprintf('CPU: %.6f s\n',tCPU);

    assert(err < 1e-5);

    rows(end+1,:) = {N,'CPU',tCPU,1,err,0};

    for k = 1:2

        d = gpuDevice(k);

        gpuFun = @() runGPU(C,G,T0,Tenv,dt,steps);

        [Tgpu,tGPU] = measure(gpuFun,repeats);

        err = max(abs(Tgpu-Tref),[],'all');
        diffCPU = max(abs(Tgpu-Tcpu),[],'all');

        fprintf('%s: %.6f s | %.3fx\n', ...
            d.Name,tGPU,tCPU/tGPU);

        assert(err < 1e-5);
        assert(diffCPU < 1e-10);

        rows(end+1,:) = { ...
            N,char(d.Name),tGPU,tCPU/tGPU,err,diffCPU};

    end

    for ratio = [0.65 0.72 0.80]

        dualFun = @() runDual( ...
            C,G,T0,Tenv,dt,steps,ratio);

        [Tdual,tDual] = measure(dualFun,repeats);

        err = max(abs(Tdual-Tref),[],'all');
        diffCPU = max(abs(Tdual-Tcpu),[],'all');

        name = sprintf('MultiGPU %.0f/%.0f', ...
            ratio*100,(1-ratio)*100);

        fprintf('%s: %.6f s | %.3fx\n', ...
            name,tDual,tCPU/tDual);

        assert(err < 1e-5);
        assert(diffCPU < 1e-10);

        rows(end+1,:) = { ...
            N,name,tDual,tCPU/tDual,err,diffCPU};

    end

    results = cell2table(rows,'VariableNames',{ ...
        'N','Backend','Time_s','Speedup_CPU', ...
        'Analytical_Error_K','CPU_GPU_Error_K'});

    writetable(results,csvFile);

    save(matFile,'results','sizes','dt','steps','repeats');

    fprintf('Intermediate results saved.\n');

end

disp(results);

fprintf('\nALL BENCHMARK TESTS PASSED\n');

end


function T = runCPU(C,G,T0,Tenv,dt,steps)

out = cell(1,9);

[out{:}] = rk4nine(C,G,T0,Tenv,dt,steps);

T = [out{:}];

end


function T = runGPU(C,G,T0,Tenv,dt,steps)

out = cell(1,9);

[out{:}] = arrayfun(@rk4nine, ...
    gpuArray(C),gpuArray(G),T0,Tenv,dt,steps);

T = gather([out{:}]);

end


function T = runDual(C,G,T0,Tenv,dt,steps,ratio)

n1 = round(numel(C)*ratio);

Cp = Composite();
Gp = Composite();

Cp{1} = C(1:n1);
Cp{2} = C(n1+1:end);

Gp{1} = G(1:n1);
Gp{2} = G(n1+1:end);

spmd
    Tlocal = runGPU(Cp,Gp,T0,Tenv,dt,steps);
end

T = [Tlocal{1};Tlocal{2}];

end


function [T,elapsed] = measure(fun,repeats)

% Warm-up
T = fun();

times = zeros(1,repeats);

for r = 1:repeats
    tic;
    T = fun();
    times(r) = toc;
end

elapsed = median(times);

end

