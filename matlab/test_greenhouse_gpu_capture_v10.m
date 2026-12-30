function test_greenhouse_gpu_capture_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

rng(42,'twister');

N = 4096;

P = repmat(F.p.',N,1);

% Deterministic test variations, not a UQ distribution
P(:,4) = P(:,4).*linspace(0.99,1.01,N).';

P(:,10) = P(:,10).*linspace(1.01,0.99,N).';

U = F.Ue;

n = size(U,1);

Ycpu = zeros(N,3);

for k = 1:n

    Ycpu(:,1) = Ycpu(:,1)+P(:,4).*U(k,1);

    Ycpu(:,2) = Ycpu(:,2)+P(:,10).*U(k,2);

    Ycpu(:,3) = Ycpu(:,3)+P(:,23).*U(k,3);

end

rows = {};

for deviceID = 1:gpuDeviceCount

    d = gpuDevice(deviceID);

    fprintf('\n========== %s ==========\n',d.Name);

    fprintf('Compute capability: %s\n', ...
        d.ComputeCapability);

    fprintf('Realizations: %d\n',N);

    fprintf('Historical input rows: %d\n',n);

    Ygpu = runCapture(P,U);

    wait(d);

    timer = tic;

    Ygpu = runCapture(P,U);

    elapsed = toc(timer);

    err = max(abs(Ygpu-Ycpu),[],'all');

    relerr = max( ...
        abs(Ygpu-Ycpu)./max(1,abs(Ycpu)), ...
        [],'all');

    fprintf('Execution time: %.6f s\n',elapsed);

    fprintf('Maximum absolute difference: %.12e\n',err);

    fprintf('Maximum relative difference: %.12e\n',relerr);

    assert(all(isfinite(Ygpu),'all'));

    assert(relerr < 1e-12, ...
        'GPU captured input test failed.');

    rows(end+1,:) = { ...
        d.Name,N,n,elapsed,err,relerr,true};

    fprintf('GPU captured parameter matrix: PASS\n');

    fprintf('GPU captured historical input matrix: PASS\n');

end

results = cell2table(rows,'VariableNames',{ ...
    'GPU','Realizations','InputRows', ...
    'Time_s','AbsError','RelError','Passed'});

disp(results);

outDir = fullfile(refRoot,'gpu_candidate17');

if ~isfolder(outDir)
    mkdir(outDir);
end

writetable(results,fullfile(outDir, ...
    'gpu_capture_test.csv'));

fprintf('\nALL GPU INPUT CAPTURE TESTS PASSED\n');

end


function Y = runCapture(P,U)

Pg = gpuArray(P);
Ug = gpuArray(U);

N = size(P,1);
n = size(U,1);

indices = gpuArray((1:N).');

[a,b,c] = arrayfun(@kernel,indices);

Y = gather([a,b,c]);

    function [a,b,c] = kernel(i)

        a = 0.0;
        b = 0.0;
        c = 0.0;

        hip = Pg(i,4);

        L = Pg(i,10);

        tau = Pg(i,23);

        for k = 1:n

            a = a+hip*Ug(k,1);

            b = b+L*Ug(k,2);

            c = c+tau*Ug(k,3);

        end

    end

end
