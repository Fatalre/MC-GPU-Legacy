function test_mc_sobol_first_order_v120

fprintf('\n========== FIRST-ORDER SOBOL ==========\n');

D = 3;
N = 16384;
seed = 52001;

expected = [
    1/14 3/7 0
    4/14 3/7 1
    9/14 0   0
];

%% Test both sampling methods

for method = ["mc","sobol"]

    fprintf('\n========== %s ==========\n',upper(method));

    before = rng;

    [U,M] = mc_sobol_design(D,N,seed,method);

    assert(isequal(before,rng));

    [U2,M2] = mc_sobol_design(D,N,seed,method);

    assert(isequal(U,U2));
    assert(isequal(M,M2));

    U3 = mc_sobol_design(D,N,seed+1,method);

    assert(~isequal(U,U3));

    fprintf('Fixed-seed reproducibility: PASS\n');
    fprintf('Global RNG isolation: PASS\n');

    %% Design dimensions

    assert(isequal(size(U),[N*(D+2),D]));

    assert(M.evaluationBudget==N*(D+2));

    assert(all(U>0 & U<1,'all'));

    fprintf('Design dimensions and budget: PASS\n');

    %% Nested block prefixes

    n = 1024;

    Us = mc_sobol_design(D,n,seed,method);

    for block = 0:D+1

        rowsSmall = block*n+(1:n);

        rowsLarge = block*N+(1:n);

        assert(isequal( ...
            Us(rowsSmall,:),U(rowsLarge,:)));

    end

    fprintf('Nested block prefixes: PASS\n');

    %% Analytical functions

    Y = evaluate(U);

    [S,meta] = mc_sobol_first_order(U,Y,M);

    assert(isequal(size(S),[D,4]));

    if method=="mc"

        tol = 0.05;

    else

        tol = 0.025;

    end

    err = max(abs(S(:,1:3)-expected),[],'all');

    disp(table( ...
        (1:D).', ...
        S(:,1),expected(:,1), ...
        S(:,2),expected(:,2), ...
        S(:,3),expected(:,3), ...
        'VariableNames',{ ...
        'Parameter', ...
        'Linear','LinearExact', ...
        'Product','ProductExact', ...
        'SingleInput','SingleInputExact'}));

    fprintf('Maximum analytical error: %.12e\n',err);

    assert(err<=tol);

    fprintf('Analytical first-order indices: PASS\n');

    %% Constant output

    assert(all(isnan(S(:,4))));

    assert(meta.undefinedOutputs(4));

    fprintf('Constant output detection: PASS\n');

    %% Exact active-input identity

    assert(abs(S(2,3)-1)<=1e-12);

    fprintf('Single active input: PASS\n');

    %% Affine invariance

    S2 = mc_sobol_first_order(U,-3*Y+7,M);

    assert(max(abs( ...
        S(:,1:3)-S2(:,1:3)),[],'all')<=1e-12);

    fprintf('Affine output invariance: PASS\n');

    %% Extreme numerical output scaling

    Ys = [
        Y(:,1)*1e200, ...
        Y(:,2)*1e-200
    ];

    Ss = mc_sobol_first_order(U,Ys,M);

    assert(max(abs( ...
        Ss-S(:,1:2)),[],'all')<=1e-12);

    fprintf('Extreme numerical scaling: PASS\n');

    %% FP32 input / FP64 statistics

    S32 = mc_sobol_first_order(U,single(Y),M);

    assert(isa(S32,'double'));

    assert(max(abs( ...
        S32(:,1:3)-S(:,1:3)),[],'all')<=1e-6);

    fprintf('FP32 input / FP64 statistics: PASS\n');

    %% No artificial clipping

    assert(~meta.clipped);

    assert(isequal(meta.negativeEstimates,S<0));

    fprintf('Unclipped estimates: PASS\n');

end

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

    mc_sobol_first_order(bad,Y,M);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InvalidSobolHybrid');

end

assert(rejected);

fprintf('\nInvalid hybrid rejection: PASS\n');

%% Invalid output sample count

rejected = false;

try

    mc_sobol_first_order(U,Y(1:end-1,:),M);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:SampleCountMismatch');

end

assert(rejected);

fprintf('Sample count mismatch rejection: PASS\n');

%% Dependent input metadata

invalid = M;

invalid.independentInputs = false;

rejected = false;

try

    mc_sobol_first_order(U,Y,invalid);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:DependentSobolInputs');

end

assert(rejected);

fprintf('Dependent input rejection: PASS\n');

%% Invalid QMC sample size

rejected = false;

try

    mc_sobol_design(D,1000,seed,'sobol');

catch

    rejected = true;

end

assert(rejected);

fprintf('Invalid QMC sample size rejection: PASS\n');

%% Nonfinite output rejection

Y(1,1) = NaN;

rejected = false;

try

    mc_sobol_first_order(U,Y,M);

catch

    rejected = true;

end

assert(rejected);

fprintf('Nonfinite output rejection: PASS\n');

fprintf('\nALL FIRST-ORDER SOBOL TESTS PASSED\n');

end


function Y = evaluate(U)

Y = [
    U(:,1)+2*U(:,2)+3*U(:,3), ...
    U(:,1).*U(:,2), ...
    U(:,2), ...
    ones(size(U,1),1)
];

end
