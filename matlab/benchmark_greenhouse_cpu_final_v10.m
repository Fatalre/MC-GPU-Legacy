function benchmark_greenhouse_cpu_final_v10(refRoot,outDir)

addpath(fullfile(refRoot,'matlab'),'-begin');

A = load(fullfile(refRoot, ...
    'mc_candidate17_v10','seed_31001','inputs.mat'));

R = load(fullfile(refRoot, ...
    'mc_candidate17_v10','seed_31001','mc_results.mat'));

V = load(fullfile(refRoot, ...
    'uq_candidate17','qoi_gpu_verification.mat'));

G = load(fullfile(outDir, ...
    'greenhouse_final_gpu_benchmark.mat'));

tol = V.tolCPU;

repeats = 3;

rows = {};
raw = {};

fprintf('\n========== CPU FP64 BENCHMARK ==========\n');

fprintf('Reference ODE: %s\n', ...
    which('greenhouse_ode_7state_fixed'));

%% Serial CPU

N = 26;

P = A.P(1:N,:);

Qref = R.Q(1:N,:);

% Warm-up

cpuOne(P(1,:).',A);

times = zeros(repeats,1);

maxError = 0;
maxClosure = 0;

for k = 1:repeats

    Q = zeros(N,8);
    E = zeros(N,1);

    timer = tic;

    for i = 1:N

        [Q(i,:),E(i)] = cpuOne(P(i,:).',A);

    end

    times(k) = toc(timer);

    [err,closure] = verify(Q,E,Qref,tol);

    maxError = max(maxError,err);
    maxClosure = max(maxClosure,closure);

    fprintf('Serial CPU repeat %d: %.6f s\n', ...
        k,times(k));

end

rows(end+1,:) = {
    N,'CPU serial',1,median(times), ...
    min(times),max(times),N/median(times), ...
    maxError,maxClosure,true
};

raw{end+1,1} = struct( ...
    'N',N,'Backend','CPU serial','Times',times);

%% Parallel CPU

pool = gcp('nocreate');

if ~isempty(pool)
    delete(pool);
end

timer = tic;

pool = parpool('Processes',8);

poolStartupSeconds = toc(timer);

assert(pool.NumWorkers==8);

fprintf('CPU pool startup: %.6f s\n', ...
    poolStartupSeconds);

% Warm-up all workers with actual thermal integrations

parfor i = 1:8

    cpuOne(A.P(i,:).',A);

end

for N = [26 520]

    fprintf('\n========== PARALLEL CPU N=%d ==========\n',N);

    P = A.P(1:N,:);

    Qref = R.Q(1:N,:);

    times = zeros(repeats,1);

    maxError = 0;
    maxClosure = 0;

    for k = 1:repeats

        Q = zeros(N,8);
        E = zeros(N,1);

        timer = tic;

        parfor i = 1:N

            [Q(i,:),E(i)] = cpuOne(P(i,:).',A);

        end

        times(k) = toc(timer);

        [err,closure] = verify(Q,E,Qref,tol);

        maxError = max(maxError,err);
        maxClosure = max(maxClosure,closure);

        fprintf('Parallel CPU repeat %d: %.6f s\n', ...
            k,times(k));

    end

    rows(end+1,:) = {
        N,'CPU parallel',8,median(times), ...
        min(times),max(times),N/median(times), ...
        maxError,maxClosure,true
    };

    raw{end+1,1} = struct( ...
        'N',N,'Backend','CPU parallel','Times',times);

end

delete(pool);

%% Results

results = cell2table(rows,'VariableNames',{
    'N','Backend','Workers','Median_s', ...
    'Min_s','Max_s','SamplesPerSecond', ...
    'MaxQoIError','MaxEnergyClosure','Passed'});

disp(results);

%% Measured GPU speedup at matching sample sizes

comparisons = {};

for i = 1:height(results)

    N = results.N(i);

    for device = ["Quadro M6000","Quadro M4000","Dual GPU"]

        subset = G.results( ...
            G.results.N==N & ...
            string(G.results.Backend)==device,:);

        if isempty(subset)
            continue;
        end

        tGPU = min(subset.Median_s);

        comparisons(end+1,:) = {
            N,results.Backend{i}, ...
            char(device),results.Median_s(i), ...
            tGPU,results.Median_s(i)/tGPU
        };

    end

end

speedups = cell2table(comparisons,'VariableNames',{
    'N','CPU_Backend','GPU_Backend', ...
    'CPU_s','GPU_s','Speedup'});

disp(speedups);

writetable(results,fullfile(outDir, ...
    'greenhouse_final_cpu_benchmark.csv'));

writetable(speedups,fullfile(outDir, ...
    'greenhouse_final_cpu_gpu_speedups.csv'));

save(fullfile(outDir, ...
    'greenhouse_final_cpu_benchmark.mat'), ...
    'results','speedups','raw','tol', ...
    'poolStartupSeconds','repeats','-v7.3');

assert(all(results.Passed));

fprintf('\nFINAL CPU-GPU FP64 BENCHMARK PASSED\n');

end


function [Q,E] = cpuOne(p,A)

[Z,Y] = simulateTrajectory( ...
    p,A.U,A.x0(:),A.Ts,A.h,false);

assert(all(isfinite(Z),'all'));
assert(all(isfinite(Y),'all'));

Q = calculateQoI( ...
    Z,Y,p,A.startRow,A.Ts);

[E,~] = energyClosure(Z,p,A.x0(:));

end


function [err,closure] = verify(Q,E,Qref,tol)

assert(all(isfinite(Q),'all'));

assert(all(abs(Q-Qref)<=tol,'all'));

assert(all(isfinite(E)));

assert(all(E>=0 & E<=1e-3));

err = max(abs(Q-Qref),[],'all');

closure = max(E);

end

function [Z,Y] = simulateTrajectory( ...
    p,U,x0,Ts,h,adaptive)

N = size(U,1);

Z = nan(N,12);
Y = nan(N,6);

z = [x0;0;0;0];

nsub = round(Ts/h);

assert(abs(nsub*h-Ts)<1e-10);

opt = odeset( ...
    'RelTol',1e-11, ...
    'AbsTol',[1e-12*ones(9,1);1e-6*ones(3,1)]);

for i = 1:N

    t = (i-1)*Ts;
    u = U(i,:).';

    [~,y] = greenhouse_ode_7state_fixed( ...
        t,z(1:9),u,p);

    Z(i,:) = z.';
    Y(i,:) = y.';

    if i==N
        break;
    end

    if adaptive

        rhs = @(tt,zz) augmentedRHS(tt,zz,u,p);

        [~,sol] = ode15s(rhs,[t,t+Ts],z,opt);

        z = sol(end,:).';

    else

        for j = 1:nsub

            tt = t+(j-1)*h;

            k1 = augmentedRHS(tt,z,u,p);

            k2 = augmentedRHS( ...
                tt+h/2,z+h*k1/2,u,p);

            k3 = augmentedRHS( ...
                tt+h/2,z+h*k2/2,u,p);

            k4 = augmentedRHS( ...
                tt+h,z+h*k3,u,p);

            z = z+h/6*(k1+2*k2+2*k3+k4);

            if any(~isfinite(z)) || ...
                    max(abs(z(1:9)))>1e6

                return;

            end

        end

    end

end

end


function dz = augmentedRHS(t,z,u,p)

x = z(1:9);

dx = greenhouse_ode_7state_fixed(t,x,u,p);

%% PCM heat flow

Qpcm = p(4)*(x(1)-x(2)) + ...
       p(25)*u(2) + ...
       p(30)*(x(9)-x(2));

%% External energy contributions

Qexternal = [
    p(2)*(u(1)-x(1))
    p(3)*u(2)
    p(22)*(20-x(1))
    p(28)*(u(1)-x(9))
    p(31)*u(2)
    p(25)*u(2)
    p(17:20).*(x(8)-x(3:6))
];

dz = [
    dx
    Qpcm
    sum(Qexternal)
    sum(abs(Qexternal))
];

end


function [relativeError,absoluteError] = ...
    energyClosure(Z,p,x0)

Eair = p(1)*(Z(:,1)-x0(1));

Egravel = ...
    (Z(:,3:6)-x0(3:6).')*p(13:16);

Efloor = p(27)*(Z(:,9)-x0(9));

Epcm = Z(:,10);

Eexternal = Z(:,11);
Eabsolute = Z(:,12);

residual = Eair+Egravel+Efloor+Epcm-Eexternal;

absoluteError = max(abs(residual));

relativeError = max( ...
    abs(residual)./max(1,Eabsolute));

end
function Q = calculateQoI(Z,Y,p,startRow,Ts)

idx = startRow:size(Z,1);

Tair = Y(idx,1);
Tpcm = Y(idx,2);

deltaPCM = Z(idx,10)-Z(startRow,10);

deltaGravel = ...
    (Z(idx,3:6)-Z(startRow,3:6))*p(13:16);

phase = Z(idx,7);

duration = sum( ...
    phase(1:end-1)>=35 & ...
    phase(1:end-1)<=40)*Ts/3600;

Q = [
    min(Tair)
    max(Tair)
    max(Tair)-min(Tair)
    max(Tpcm)
    max(deltaPCM)/1000
    max(deltaGravel)/1000
    deltaGravel(end)/1000
    duration
].';

end
