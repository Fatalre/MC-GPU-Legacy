function benchmark_multigpu_v02

clc;
rng(42,'twister');

fprintf('MC-GPU Legacy v0.2.0\n');
fprintf('Multi-GPU RK4 Benchmark\n\n');

sizes = [100000 1000000];
steps = 2400;
dt = 6;
T0 = 20;
Tenv = 45;

assert(gpuDeviceCount >= 2, ...
    'Two GPUs are required');

pool = parpool('Processes',2);
cleanup = onCleanup(@() delete(pool));

% Assign one GPU to each worker
spmd
    dev = gpuDevice(spmdIndex);
    fprintf('Worker %d: %s\n',spmdIndex,dev.Name);

    % Compile and warm up GPU kernel
    warm = gather(arrayfun(@rk4thermal, ...
        gpuArray(30000),gpuArray(8), ...
        T0,Tenv,dt,steps));
end

% Warm up single-GPU backend
gpuDevice(1);

warm = gather(arrayfun(@rk4thermal, ...
    gpuArray(30000),gpuArray(8), ...
    T0,Tenv,dt,steps));

rows = {};

for N = sizes

    fprintf('\n========== N = %d ==========\n',N);

    C = 20000 + 30000*rand(N,1);
    G = 4 + 8*rand(N,1);

    Tref = Tenv + (T0-Tenv).*exp(-G./C*dt*steps);

    % CPU baseline
    tic;
    Tcpu = rk4thermal(C,G,T0,Tenv,dt,steps);
    tCPU = toc;

    fprintf('CPU: %.6f s\n',tCPU);

    assert(max(abs(Tcpu-Tref)) < 1e-5);

    % Single GPU M6000
    times = zeros(1,3);

    for r = 1:3

        tic;
        Tsingle = gather(arrayfun(@rk4thermal, ...
            gpuArray(C),gpuArray(G), ...
            T0,Tenv,dt,steps));
        times(r) = toc;

    end

    tSingle = median(times);

    fprintf('M6000: %.6f s\n',tSingle);

    assert(max(abs(Tsingle-Tcpu)) < 1e-10);

    % Compare different distribution strategies
    for ratio = [0.50 0.72]

        times = zeros(1,3);

        for r = 1:3

            tic;
            Tdual = dualRun( ...
                C,G,T0,Tenv,dt,steps,ratio);
            times(r) = toc;

        end

        tDual = median(times);

        err = max(abs(Tdual-Tcpu));

        fprintf('\nM6000/M4000: %.0f/%.0f\n', ...
            ratio*100,(1-ratio)*100);

        fprintf('Dual GPU: %.6f s\n',tDual);
        fprintf('Speedup vs CPU: %.3fx\n',tCPU/tDual);
        fprintf('Speedup vs M6000: %.3fx\n',tSingle/tDual);
        fprintf('CPU-GPU error: %.12e K\n',err);

        assert(err < 1e-10);

        rows(end+1,:) = { ...
            N,ratio,tCPU,tSingle,tDual, ...
            tCPU/tDual,tSingle/tDual,err};

    end
end

results = cell2table(rows,'VariableNames',{ ...
    'N','M6000_Fraction','CPU_s','M6000_s', ...
    'Dual_GPU_s','Speedup_CPU','Speedup_M6000', ...
    'Error_K'});

disp(results);

base = fileparts(fileparts(mfilename('fullpath')));

writetable(results,fullfile(base, ...
    'results','benchmark_multigpu.csv'));

save(fullfile(base,'results', ...
    'benchmark_multigpu.mat'),'results');

fprintf('\nALL MULTI-GPU TESTS PASSED\n');

end


function output = dualRun(C,G,T0,Tenv,dt,steps,ratio)

N = numel(C);
n1 = round(N*ratio);

Cp = Composite();
Gp = Composite();

Cp{1} = C(1:n1);
Cp{2} = C(n1+1:end);

Gp{1} = G(1:n1);
Gp{2} = G(n1+1:end);

spmd

    Tlocal = gather(arrayfun(@rk4thermal, ...
        gpuArray(Cp),gpuArray(Gp), ...
        T0,Tenv,dt,steps));

end

output = [Tlocal{1};Tlocal{2}];

end


function T = rk4thermal(C,G,T0,Tenv,dt,steps)

T = T0 + 0.*C;
a = G./C;

for i = 1:steps

    k1 = a.*(Tenv-T);
    k2 = a.*(Tenv-(T+0.5*dt*k1));
    k3 = a.*(Tenv-(T+0.5*dt*k2));
    k4 = a.*(Tenv-(T+dt*k3));

    T = T + dt/6.*(k1+2*k2+2*k3+k4);

end

end
