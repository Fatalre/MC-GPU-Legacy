function test_mc_sobol_total_order_v120

fprintf('\n========== TOTAL-ORDER SOBOL ==========\n');

D = 3;
N = 16384;
seed = 52001;

expected = [
    1/14 4/7 0
    4/14 4/7 1
    9/14 0   0
];

expectedInteraction = [
    0 1/7 0
    0 1/7 0
    0 0   0
];

%% Both sampling methods

for method = ["mc","sobol"]

    fprintf('\n========== %s ==========\n',upper(method));

    before = rng;

    [U,M] = mc_sobol_design(D,N,seed,method);

    Y = evaluate(U);

    [ST,meta] = mc_sobol_total_order(U,Y,M);

    assert(isequal(before,rng));

    assert(isequal(size(ST),[D,4]));

    ST2 = mc_sobol_total_order(U,Y,M);

    assert(isequaln(ST,ST2));

    fprintf('Reproducibility: PASS\n');
    fprintf('Global RNG isolation: PASS\n');

    %% Analytical total-order indices

    if method=="mc"
        tol = 0.05;
    else
        tol = 0.025;
    end

    err = max(abs(ST(:,1:3)-expected),[],'all');

    disp(table( ...
        (1:D).', ...
        ST(:,1),expected(:,1), ...
        ST(:,2),expected(:,2), ...
        ST(:,3),expected(:,3), ...
        'VariableNames',{ ...
        'Parameter', ...
        'Linear','LinearExact', ...
        'Product','ProductExact', ...
        'SingleInput','SingleInputExact'}));

    fprintf('Maximum analytical error: %.12e\n',err);

    assert(err<=tol);

    fprintf('Analytical total-order indices: PASS\n');

    %% Direct estimator reference

    YA = Y(1:N,:);

    YB = Y(N+1:2*N,:);

    V = var([YA;YB],1,1);

    direct = nan(D,4);

    for i = 1:D

        rows = (i+1)*N+(1:N);

        C = Y(rows,:);

        direct(i,1:3) = mean( ...
            (YA(:,1:3)-C(:,1:3)).^2,1) ...
            ./(2*V(1:3));

    end

    directError = max(abs( ...
        direct(:,1:3)-ST(:,1:3)),[],'all');

    fprintf('Direct estimator difference: %.12e\n', ...
        directError);

    assert(directError<=1e-12);

    fprintf('Direct estimator reference: PASS\n');

    %% First-order comparison on identical design

    S = mc_sobol_first_order(U,Y,M);

    interaction = ST(:,1:3)-S(:,1:3);

    interactionError = max(abs( ...
        interaction-expectedInteraction),[],'all');

    fprintf('Maximum interaction error: %.12e\n', ...
        interactionError);

    assert(interactionError<=2*tol);

    fprintf('First/total-order comparison: PASS\n');

    %% Exactly inactive parameters

    assert(ST(3,2)==0);
    assert(ST(1,3)==0);
    assert(ST(3,3)==0);

    fprintf('Inactive parameter detection: PASS\n');

    %% Constant output

    assert(all(isnan(ST(:,4))));

    assert(meta.undefinedOutputs(4));

    fprintf('Constant output detection: PASS\n');

    %% Linear model total-order sum

    assert(abs(sum(ST(:,1))-1)<=D*tol);

    fprintf('Additive model variance decomposition: PASS\n');

    %% Nonnegative total-order estimates

    assert(all(ST(:,1:3)>=0,'all'));

    fprintf('Nonnegative estimates: PASS\n');

    %% Affine invariance

    Sa = mc_sobol_total_order(U,-3*Y+7,M);

    assert(max(abs( ...
        Sa(:,1:3)-ST(:,1:3)),[],'all')<=1e-12);

    fprintf('Affine output invariance: PASS\n');

    %% Extreme output scales

    Ys = [
        Y(:,1)*1e200, ...
        Y(:,2)*1e-200
    ];

    Ss = mc_sobol_total_order(U,Ys,M);

    assert(max(abs( ...
        Ss-ST(:,1:2)),[],'all')<=1e-12);

    fprintf('Extreme numerical scaling: PASS\n');

    %% FP32 inputs / FP64 statistics

    S32 = mc_sobol_total_order(U,single(Y),M);

    assert(isa(S32,'double'));

    assert(max(abs( ...
        S32(:,1:3)-ST(:,1:3)),[],'all')<=1e-6);

    fprintf('FP32 input / FP64 statistics: PASS\n');

    %% Shared evaluation budget

    assert(meta.evaluationBudget==N*(D+2));

    assert(~meta.clipped);

    fprintf('Shared model evaluation budget: PASS\n');

end

%% Explicit finite-budget estimate above one

% Hand-constructed deterministic pick-freeze design.
% This checks estimator behavior, not sampling validity.

U = [
    0.1
    0.2
    0.8
    0.9
    0.8
    0.9
];

M.method = 'sobol-pick-freeze';
M.sampler = 'deterministic-test';
M.D = 1;
M.N = 2;
M.seed = 0;
M.layout = 'A-B-AB';
M.independentInputs = true;
M.evaluationBudget = 6;

[ST,meta] = mc_sobol_total_order(U,U,M);

fprintf('\nUnclipped total-order estimate: %.12f\n',ST);

assert(abs(ST-1.96)<=1e-12);

assert(meta.aboveOneEstimates);

assert(~meta.clipped);

fprintf('Above-one estimate retained: PASS\n');

%% Invalid hybrid design

[U,M] = mc_sobol_design(D,1024,seed,'sobol');

Y = evaluate(U);

bad = U;

row = 2*M.N+1;

bad(row,1) = mod(bad(row,1)+0.25,1);

if bad(row,1)==0
    bad(row,1) = 0.125;
end

rejected = false;

try

    mc_sobol_total_order(bad,Y,M);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InvalidSobolHybrid');

end

assert(rejected);

fprintf('Invalid hybrid rejection: PASS\n');

%% Mismatched sample count

rejected = false;

try

    mc_sobol_total_order(U,Y(1:end-1,:),M);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:SampleCountMismatch');

end

assert(rejected);

fprintf('Sample count mismatch rejection: PASS\n');

%% Dependent input rejection

badMeta = M;

badMeta.independentInputs = false;

rejected = false;

try

    mc_sobol_total_order(U,Y,badMeta);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:DependentSobolInputs');

end

assert(rejected);

fprintf('Dependent input rejection: PASS\n');

%% Nonfinite outputs

Y(1,1) = Inf;

rejected = false;

try

    mc_sobol_total_order(U,Y,M);

catch

    rejected = true;

end

assert(rejected);

fprintf('Nonfinite output rejection: PASS\n');

fprintf('\nALL TOTAL-ORDER SOBOL TESTS PASSED\n');

end


function Y = evaluate(U)

Y = [
    U(:,1)+2*U(:,2)+3*U(:,3), ...
    U(:,1).*U(:,2), ...
    U(:,2), ...
    ones(size(U,1),1)
];

end
