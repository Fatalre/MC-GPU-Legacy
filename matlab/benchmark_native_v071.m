
function benchmark_native_v071

clc;
rng(42,'twister');

fprintf('MC-GPU Legacy v0.7.1\n');
fprintf('MATLAB vs Native CUDA\n\n');

base = fileparts(pwd);
exe = fullfile(base,'bin','mc_cuda9');

assert(isfile(exe));

work = tempname;
mkdir(work);

cleanup = onCleanup(@() rmdir(work,'s'));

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

    P = [C,G];

    E = exp((G./C)*(dt*steps*diag(D).'));
    B = V.'*u0;

    Tref = Tenv + (E.*B.')*V.';

    for k = 1:gpuDeviceCount

        d = gpuDevice(k);

        for precision = ["double","single"]

            fprintf('\nGPU: %s | %s\n',d.Name,precision);

            % MATLAB GPU warm-up
            Tmat = runMatlab(P,T0,Tenv,dt,steps,precision);

            tMat = zeros(1,3);

            for r = 1:3

                tic;

                Tmat = runMatlab( ...
                    P,T0,Tenv,dt,steps,precision);

                tMat(r) = toc;

            end

            % Native CUDA warm-up
            runNative(exe,P,T0,Tenv,dt,steps, ...
                k-1,precision,work);

            tKernel = zeros(1,3);
            tCuda = zeros(1,3);
            tFull = zeros(1,3);

            for r = 1:3

                [Tnative,tKernel(r),tCuda(r),tFull(r)] = ...
                    runNative(exe,P,T0,Tenv,dt,steps, ...
                    k-1,precision,work);

            end

            matTime = median(tMat);
            nativeKernel = median(tKernel);
            nativeCuda = median(tCuda);
            nativeFull = median(tFull);

            errMat = max(abs(double(Tmat)-Tref),[],'all');

            errNative = max(abs( ...
                double(Tnative)-Tref),[],'all');

            errCompare = max(abs( ...
                double(Tnative)-double(Tmat)),[],'all');

            fprintf('MATLAB GPU: %.6f s\n',matTime);
            fprintf('Native kernel: %.6f s\n',nativeKernel);
            fprintf('Native CUDA total: %.6f s\n',nativeCuda);
            fprintf('Native full process: %.6f s\n',nativeFull);

            fprintf('Native CUDA speedup: %.3fx\n', ...
                matTime/nativeCuda);

            fprintf('Native full speedup: %.3fx\n', ...
                matTime/nativeFull);

            fprintf('MATLAB analytical error: %.12e K\n',errMat);
            fprintf('Native analytical error: %.12e K\n',errNative);
            fprintf('MATLAB-Native difference: %.12e K\n',errCompare);

            if precision == "double"
                assert(errNative < 1e-5);
                assert(errCompare < 1e-10);
            else
                assert(errNative < 1e-3);
                assert(errCompare < 1e-3);
            end

            rows(end+1,:) = { ...
                N,char(d.Name),char(precision), ...
                matTime,nativeKernel,nativeCuda,nativeFull, ...
                matTime/nativeCuda,matTime/nativeFull, ...
                errMat,errNative,errCompare};

        end
    end
end

results = cell2table(rows,'VariableNames',{ ...
    'N','GPU','Precision','MATLAB_s', ...
    'Native_Kernel_s','Native_CUDA_s','Native_Full_s', ...
    'Native_CUDA_Speedup','Native_Full_Speedup', ...
    'MATLAB_Error_K','Native_Error_K','Difference_K'});

disp(results);

writetable(results,fullfile(base, ...
    'results','benchmark_native.csv'));

save(fullfile(base,'results', ...
    'benchmark_native.mat'),'results');

fprintf('\nALL NATIVE CUDA TESTS PASSED\n');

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


function [Y,tKernel,tCuda,tFull] = runNative( ...
    exe,P,T0,Tenv,dt,steps,device,precision,work)

timer = tic;

N = size(P,1);

input = fullfile(work,'input.bin');
output = fullfile(work,'output.bin');

fid = fopen(input,'wb','ieee-le');

assert(fid >= 0);

count = fwrite(fid,P,'double');

fclose(fid);

assert(count == numel(P));

if precision == "single"
    mode = 'fp32';
else
    mode = 'fp64';
end

cmd = sprintf( ...
    '/usr/bin/env -u LD_LIBRARY_PATH "%s" %d %.17g %d %.17g %.17g %d %s "%s" "%s"', ...
    exe,N,dt,steps,T0,Tenv,device,mode,input,output);

[status,log] = system(cmd);

assert(status == 0,'Native CUDA failed:\n%s',log);

kernelToken = regexp(log, ...
    'CUDA kernel:\s+([0-9.eE+-]+)\s+ms', ...
    'tokens','once');

cudaToken = regexp(log, ...
    'CUDA total:\s+([0-9.eE+-]+)\s+ms', ...
    'tokens','once');

assert(~isempty(kernelToken));
assert(~isempty(cudaToken));

tKernel = str2double(kernelToken{1})/1000;
tCuda = str2double(cudaToken{1})/1000;

fid = fopen(output,'rb','ieee-le');

assert(fid >= 0);

[Y,count] = fread(fid,[N,9], ...
    [char(precision) '=>' char(precision)]);

fclose(fid);

assert(count == N*9);

tFull = toc(timer);

end

