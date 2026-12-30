function test_mc_sobol_uncertainty_v120

fprintf('\n========== SOBOL UNCERTAINTY ==========\n');

tol = 1e-12;

%% Independent statistical reference

R = 8;

seeds = 73001:73008;

x = [
    0.21
    0.27
    0.29
    0.32
    0.35
    0.36
    0.41
    0.44
];

S = reshape(x,1,1,R);

ST = S+0.2;

A = mc_sobol_replicate_uncertainty( ...
    S,ST,seeds,0.05);

mu = mean(x);

sigma = std(x,0);

sem = sigma/sqrt(R);

crit = tinv(0.975,R-1);

expected = [
    mu-crit*sem
    mu+crit*sem
];

T = A.firstOrder;

err = max(abs([
    T.CI_Low
    T.CI_High
]-expected));

assert(abs(T.Estimate-mu)<=tol);
assert(abs(T.SD-sigma)<=tol);
assert(abs(T.SEM-sem)<=tol);

assert(err<=tol);

assert(abs(A.criticalValue-crit)<=tol);

assert(T.IntervalAvailable);

fprintf('Student-t reference error: %.12e\n',err);

fprintf('Student-t reference verification: PASS\n');

%% Paired interaction uncertainty

paired = mc_sobol_replicate_uncertainty( ...
    S,S,seeds);

assert(paired.interaction.Estimate==0);
assert(paired.interaction.SD==0);

assert(paired.interaction.Degenerate);

assert(~paired.interaction.IntervalAvailable);

assert(isnan(paired.interaction.CI_Low));
assert(isnan(paired.interaction.CI_High));

fprintf('Paired interaction verification: PASS\n');

%% Nonconstant paired differences

v = reshape( ...
    [0.10 0.11 0.08 0.12 ...
     0.09 0.14 0.10 0.13],1,1,R);

ST = S+v;

A = mc_sobol_replicate_uncertainty(S,ST,seeds);

z = reshape(ST-S,R,1);

assert(abs( ...
    A.interaction.Estimate-mean(z))<=tol);

assert(abs( ...
    A.interaction.SD-std(z,0))<=tol);

assert(A.interaction.IntervalAvailable);

fprintf('Nonconstant paired differences: PASS\n');

%% Constant replicate estimates

B = repmat(0.25,1,1,R);

A = mc_sobol_replicate_uncertainty(B,B,seeds);

assert(A.firstOrder.Degenerate);

assert(~A.firstOrder.IntervalAvailable);

assert(A.firstOrder.SEM==0);

assert(isnan(A.firstOrder.CI_Low));

fprintf('Degenerate replicate rejection: PASS\n');

%% Undefined replicate

B = S;

B(1,1,3) = NaN;

A = mc_sobol_replicate_uncertainty(B,ST,seeds);

assert(A.firstOrder.ValidReplicates==R-1);

assert(~A.firstOrder.IntervalAvailable);

assert(isnan(A.firstOrder.Estimate));

assert(~A.interaction.IntervalAvailable);

fprintf('Undefined replicate handling: PASS\n');

%% No artificial clipping

A = mc_sobol_replicate_uncertainty( ...
    S-0.5,ST+1,seeds);

assert(A.firstOrder.Estimate<0);

assert(A.totalOrder.Estimate>1);

assert(A.firstOrder.CI_Low<0);

assert(A.totalOrder.CI_High>1);

assert(~A.clipped);

fprintf('Unclipped confidence intervals: PASS\n');

%% Duplicate seed rejection

rejected = false;

try

    mc_sobol_replicate_uncertainty( ...
        S,ST,ones(1,R));

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:DuplicateReplicateSeeds');

end

assert(rejected);

fprintf('Duplicate seed rejection: PASS\n');

%% Insufficient replicates

rejected = false;

try

    mc_sobol_replicate_uncertainty( ...
        S(:,:,1),ST(:,:,1),73001);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InsufficientReplicates');

end

assert(rejected);

fprintf('Insufficient replicate rejection: PASS\n');

%% Changed array dimensions

rejected = false;

try

    mc_sobol_replicate_uncertainty( ...
        S,ST(:,:,1:end-1),seeds);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:ReplicateSizeMismatch');

end

assert(rejected);

fprintf('Replicate size mismatch rejection: PASS\n');

%% End-to-end randomized studies

D = 3;
N = 1024;

seeds = 73101:73116;

expectedS = [
    1/14 3/7 0
    4/14 3/7 1
    9/14 0   0
];

expectedST = [
    1/14 4/7 0
    4/14 4/7 1
    9/14 0   0
];

for method = ["mc","sobol"]

    fprintf('\n========== %s ==========\n',upper(method));

    before = rng;

    [A,S,ST] = mc_sobol_replicates( ...
        @evaluate,D,N,seeds,method,0.05);

    assert(isequal(before,rng));

    assert(isequal(size(S),[D 4 16]));

    assert(isequal(size(ST),[D 4 16]));

    assert(A.totalEvaluations==16*N*(D+2));

    AS = A.firstOrder.Estimate;

    AST = A.totalOrder.Estimate;

    AS = reshape(AS,D,4);

    AST = reshape(AST,D,4);

    errS = max(abs( ...
        AS(:,1:3)-expectedS),[],'all');

    errST = max(abs( ...
        AST(:,1:3)-expectedST),[],'all');

    fprintf('Mean first-order error: %.12e\n',errS);

    fprintf('Mean total-order error: %.12e\n',errST);

    assert(errS<=0.08);
    assert(errST<=0.08);

    assert(all(isnan(AS(:,4))));
    assert(all(isnan(AST(:,4))));

    disp(A.firstOrder);
    disp(A.totalOrder);
    disp(A.interaction);

    [B,S2,ST2] = mc_sobol_replicates( ...
        @evaluate,D,N,seeds,method,0.05);

    assert(isequaln(S,S2));
    assert(isequaln(ST,ST2));

    assert(isequaln(A.firstOrder,B.firstOrder));

    assert(isequaln(A.totalOrder,B.totalOrder));

    assert(isequaln(A.interaction,B.interaction));

    assert(isequal(before,rng));

    fprintf('Independent seed reproducibility: PASS\n');

    fprintf('Shared evaluation budget: PASS\n');

    fprintf('Global RNG isolation: PASS\n');

end

fprintf('\nALL SOBOL UNCERTAINTY TESTS PASSED\n');

end


function Y = evaluate(U)

Y = [
    U(:,1)+2*U(:,2)+3*U(:,3), ...
    U(:,1).*U(:,2), ...
    U(:,2), ...
    ones(size(U,1),1)
];

end
