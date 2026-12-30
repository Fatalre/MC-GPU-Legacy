function greenhouse_temporal_refinement_v10(refRoot)

addpath(fullfile(refRoot,'matlab'),'-begin');

B = load(fullfile(refRoot, ...
    'uq_candidate17','temporal_baseline.mat'));

steps = [10 5 2.5 1.25 0.625];

tol = 0.01;

rows = {};

for h = steps

    fprintf('\n========== RK4 %.4f s ==========\n',h);

    timer = tic;

    [X,Y] = simulateRK4( ...
        B.p,B.U,B.x0,B.Ts,h);

    elapsed = toc(timer);

    errX = max(abs(X-B.Xref),[],'all');

    errY = max(abs(Y-B.Yref),[],'all');

    passed = errX<=tol && errY<=tol;

    fprintf('Time: %.6f s\n',elapsed);

    fprintf('Maximum state error: %.12e K\n',errX);

    fprintf('Maximum output error: %.12e K\n',errY);

    fprintf('Accuracy test: %d\n',passed);

    rows(end+1,:) = { ...
        h,elapsed,errX,errY,passed};

end

results = cell2table(rows,'VariableNames',{
    'Step_s','Time_s','StateError_K', ...
    'OutputError_K','Passed'});

disp(results);

valid = results.Step_s(results.Passed);

assert(~isempty(valid), ...
    'No RK4 step passed.');

selectedStep = max(valid);

fprintf('\nSELECTED RK4 STEP: %.6f s\n',selectedStep);

outDir = fullfile(refRoot,'uq_candidate17');

writetable(results,fullfile(outDir, ...
    'temporal_refinement.csv'));

save(fullfile(outDir,'temporal_refinement.mat'), ...
    'results','selectedStep','tol');

fprintf('\nTEMPORAL REFINEMENT COMPLETED\n');

end


function [X,Y] = simulateRK4(p,U,x0,Ts,h)

N = size(U,1);

nsub = round(Ts/h);

assert(abs(nsub*h-Ts)<1e-10);

X = zeros(N,9);
Y = zeros(N,6);

x = x0(:);

for i = 1:N

    t = (i-1)*Ts;

    u = U(i,:).';

    [~,y] = greenhouse_ode_7state_fixed(t,x,u,p);

    X(i,:) = x.';
    Y(i,:) = y.';

    if i==N
        break;
    end

    rhs = @(tt,xx) ...
        greenhouse_ode_7state_fixed(tt,xx,u,p);

    for j = 1:nsub

        tt = t+(j-1)*h;

        k1 = rhs(tt,x);

        k2 = rhs(tt+h/2,x+h*k1/2);

        k3 = rhs(tt+h/2,x+h*k2/2);

        k4 = rhs(tt+h,x+h*k3);

        x = x+h/6*(k1+2*k2+2*k3+k4);

    end

    assert(all(isfinite(x)));

end

end
