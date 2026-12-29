function test_greenhouse_ptx_smoke_v10(refRoot)

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

R = load(fullfile(refRoot, ...
    'numerical_candidate17','numerical_results.mat'));

P = repmat(F.p.',64,1);

U = F.Ue;
x0 = F.x0;
Ts = F.TsTrain;
h = R.selectedStep;

for k = 1:gpuDeviceCount

    d = gpuDevice(k);

    fprintf('\n========== %s ==========\n',d.Name);

    [Xref,Yref,Eref] = greenhouse_rk4_gpu64_energy( ...
        P,U,x0,Ts,h);

    for precision = ["double","single"]

        if precision=="double"
            tol = 1e-9;
        else
            tol = 0.005;
        end

        for variant = ["strict","fma"]

            [X,Y,E] = greenhouse_rk4_ptx( ...
                P,U,x0,Ts,h,precision,variant);

            errX = max(abs(double(X)-Xref),[],'all');

            errY = max(abs(double(Y)-Yref),[],'all');

            errE = max( ...
                abs(double(E)-Eref)./ ...
                max(1,abs(Eref(:,3))),[],'all');

            fprintf('\nPrecision: %s | Variant: %s\n', ...
                precision,variant);

            fprintf('State error: %.12e K\n',errX);

            fprintf('Output error: %.12e K\n',errY);

            fprintf('Relative energy difference: %.12e\n',errE);

            assert(errX<=tol);
            assert(errY<=tol);

            if precision=="double"
                assert(errE<=1e-8);
            else
                assert(errE<=1e-3);
            end

            fprintf('PTX smoke test: PASS\n');

        end

    end

end

fprintf('\nALL GREENHOUSE PTX SMOKE TESTS PASSED\n');

end
