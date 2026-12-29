function benchmark_rk4_v01

clc;

fprintf('========================================\n');
fprintf(' MC-GPU Legacy v0.1.0\n');
fprintf(' Thermal Monte Carlo RK4 Benchmark\n');
fprintf('========================================\n\n');

rng(42,'twister');

sizes = [200 1500 10000 100000];

dt = 60;
steps = 240;

T0 = 20;
Tenv = 45;

rows = {};

for N = sizes

    fprintf('\n========== N = %d ==========\n',N);

    % Random thermal parameters
    C = 20000 + 30000*rand(N,1);
    G = 4 + 8*rand(N,1);

    % Analytical reference
    Tref = Tenv + (T0-Tenv).*exp(-G./C*dt*steps);

    % CPU benchmark
    cpuFunction = @() rk4thermal( ...
        C,G,T0,Tenv,dt,steps);

    Tcpu = cpuFunction();
    tCPU = timeit(cpuFunction);

    errCPU = max(abs(Tcpu-Tref));

    fprintf('CPU time: %.6f s\n',tCPU);
    fprintf('CPU analytical error: %.12e K\n',errCPU);
    fprintf('Mean temperature: %.6f C\n',mean(Tcpu));
    fprintf('Temperature STD: %.6f K\n',std(Tcpu));

    assert(errCPU < 1e-5,'CPU accuracy test failed');

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        fprintf('\nGPU: %s\n',d.Name);

        Cg = gpuArray(C);
        Gg = gpuArray(G);

        gpuFunction = @() arrayfun( ...
            @rk4thermal,Cg,Gg,T0,Tenv,dt,steps);

        % Warm-up and GPU kernel compilation
        Tg = gpuFunction();
        wait(d);

        % GPU computation time
        tGPU = gputimeit(gpuFunction);

        Tgpu = gather(Tg);

        % End-to-end benchmark
        tic;
        Tout = gather(arrayfun( ...
            @rk4thermal, ...
            gpuArray(C),gpuArray(G), ...
            T0,Tenv,dt,steps));
        tTotal = toc;

        errGPU = max(abs(Tgpu-Tref));
        errCPU_GPU = max(abs(Tcpu-Tgpu));

        speedup = tCPU/tGPU;
        speedupTotal = tCPU/tTotal;

        fprintf('GPU kernel time: %.6f s\n',tGPU);
        fprintf('GPU total time: %.6f s\n',tTotal);
        fprintf('Kernel speedup: %.2fx\n',speedup);
        fprintf('Total speedup: %.2fx\n',speedupTotal);
        fprintf('GPU analytical error: %.12e K\n',errGPU);
        fprintf('CPU-GPU difference: %.12e K\n',errCPU_GPU);

        assert(errGPU < 1e-5,'GPU accuracy test failed');
        assert(errCPU_GPU < 1e-10,'CPU-GPU mismatch');
        assert(max(abs(Tcpu-Tout)) < 1e-10);

        rows(end+1,:) = { ...
            N, char(d.Name), tCPU, tGPU, tTotal, ...
            speedup, speedupTotal, ...
            errCPU, errGPU, errCPU_GPU};

        clear Cg Gg Tg gpuFunction;

    end
end

results = cell2table(rows,'VariableNames',{ ...
    'N','GPU','CPU_s','GPU_s','GPU_Total_s', ...
    'Speedup','Speedup_Total', ...
    'CPU_Error_K','GPU_Error_K','CPU_GPU_Error_K'});

disp(results);

baseDir = fileparts(fileparts(mfilename('fullpath')));
outputDir = fullfile(baseDir,'results');

writetable(results,fullfile(outputDir,'benchmark_rk4.csv'));
save(fullfile(outputDir,'benchmark_rk4.mat'),'results');

fprintf('\nALL ACCURACY TESTS PASSED\n');
fprintf('Results saved successfully.\n');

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
