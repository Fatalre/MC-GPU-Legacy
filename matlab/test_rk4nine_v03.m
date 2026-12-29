
clear;
clc;

rng(42);

N = 10000;
dt = 60;
steps = 1440;
T0 = 20;
Tenv = 45;

C = 20000 + 30000*rand(N,1);
G = 4 + 8*rand(N,1);

A = diag(-2*ones(9,1));
A = A + diag(ones(8,1),1);
A = A + diag(ones(8,1),-1);

[V,D] = eig(A);

u0 = (T0 + ((1:9)-5)*0.5 - Tenv).';

E = exp((G./C)*(dt*steps*diag(D).'));
B = V.'*u0;
Tref = Tenv + (E.*B.')*V.';

fprintf('MC-GPU Legacy v0.3.0\n');
fprintf('Nine-state thermal RK4 test\n');
fprintf('MC samples: %d\n',N);
fprintf('Integration steps: %d\n\n',steps);

out = cell(1,9);

tic;
[out{:}] = rk4nine(C,G,T0,Tenv,dt,steps);
Tcpu = [out{:}];
tCPU = toc;

errCPU = max(abs(Tcpu-Tref),[],'all');

fprintf('CPU Time: %.6f s\n',tCPU);
fprintf('CPU analytical error: %.12e K\n',errCPU);

assert(errCPU < 1e-5);

for k = 1:gpuDeviceCount

    d = gpuDevice(k);

    Cg = gpuArray(C);
    Gg = gpuArray(G);

    [out{:}] = arrayfun(@rk4nine,Cg,Gg,T0,Tenv,dt,steps);

    wait(d);

    tic;

    [out{:}] = arrayfun(@rk4nine,Cg,Gg,T0,Tenv,dt,steps);

    Tgpu = gather([out{:}]);

    tGPU = toc;

    errGPU = max(abs(Tgpu-Tref),[],'all');
    errCompare = max(abs(Tgpu-Tcpu),[],'all');

    fprintf('\nGPU: %s\n',d.Name);
    fprintf('GPU Time: %.6f s\n',tGPU);
    fprintf('Speedup: %.3fx\n',tCPU/tGPU);
    fprintf('Analytical error: %.12e K\n',errGPU);
    fprintf('CPU-GPU error: %.12e K\n',errCompare);

    assert(errGPU < 1e-5);
    assert(errCompare < 1e-10);

    clear out Cg Gg;
    out = cell(1,9);

end

fprintf('\nALL NINE-STATE TESTS PASSED\n');

