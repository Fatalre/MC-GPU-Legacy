function test_mc_sensitivity_prcc_v120

fprintf('\n========== PRCC SENSITIVITY ==========\n');

tol = 1e-10;

%% Analytical factorial example

x = repmat([-1;-1;1;1],20,1);

z = repmat([-1;1;-1;1],20,1);

P = [x,z];

Y = [
    2*x+z, ...
    -2*x+z, ...
    x
];

[R,M] = mc_sensitivity_prcc(P,Y);

expected = [
    1 -1
    1  1
];

assert(max(abs(R(:,1:2)-expected),[],'all')<=tol);

assert(abs(R(1,3)-1)<=tol);

assert(isnan(R(2,3)));

assert(M.validPairs(1,3));

assert(~M.validPairs(2,3));

disp(R);

fprintf('Analytical partial rank correlation: PASS\n');

%% Independent MATLAB reference

before = rng;

stream = RandStream('mt19937ar','Seed',42003);

P = randn(stream,10000,5);

% Introduce correlated input parameters.

P(:,2) = 0.75*P(:,1)+0.5*P(:,2);

Y = [
    P(:,1).^3-P(:,2), ...
    exp(P(:,3))+P(:,4), ...
    P(:,4)-2*P(:,5)
];

[R,M] = mc_sensitivity_prcc(P,Y);

reference = nan(5,3);

for j = 1:5

    controls = setdiff(1:5,j);

    for q = 1:3

        reference(j,q) = partialcorr( ...
            P(:,j),Y(:,q),P(:,controls), ...
            'Type','Spearman');

    end

end

err = max(abs(R-reference),[],'all');

fprintf('MATLAB reference difference: %.12e\n',err);

fprintf('Design condition number: %.6e\n', ...
    M.conditionNumber);

assert(err<=tol);

assert(isequal(before,rng));

fprintf('MATLAB partialcorr verification: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Monotonic transformation invariance

P2 = P;

P2(:,1) = exp(P(:,1));

P2(:,3) = P(:,3).^3;

R2 = mc_sensitivity_prcc(P2,Y);

assert(max(abs(R-R2),[],'all')<=tol);

fprintf('Monotonic transformation invariance: PASS\n');

%% Constant input and output

P = [x,z,ones(size(x))];

Y = [2*x+z,ones(size(x))];

[R,M] = mc_sensitivity_prcc(P,Y);

assert(all(isnan(R(3,:))));
assert(all(isnan(R(:,2))));

assert(M.constantInputs(3));
assert(M.constantOutputs(2));

assert(max(abs(R(1:2,1)-1))<=tol);

fprintf('Constant columns: PASS\n');

%% Exactly collinear input parameters

P = [x,z,x];

Y = 2*x+z;

[R,M] = mc_sensitivity_prcc(P,Y);

assert(all(isnan(R),'all'));

assert(strcmp(M.status,'rank-deficient-design'));

assert(M.designRank==2);

assert(isinf(M.conditionNumber));

fprintf('Multicollinearity detection: PASS\n');

%% Insufficient residual dimension

P = eye(4);

Y = (1:4).';

[R,M] = mc_sensitivity_prcc(P,Y);

assert(all(isnan(R),'all'));

assert(strcmp(M.status, ...
    'insufficient-residual-dimension'));

fprintf('Insufficient residual dimension: PASS\n');

%% Single input reduces to Spearman

P = x;

Y = x;

R1 = mc_sensitivity_prcc(P,Y);

R2 = mc_sensitivity_spearman(P,Y);

assert(abs(R1-R2)<=tol);

fprintf('Single-input Spearman equivalence: PASS\n');

%% No active inputs

[R,M] = mc_sensitivity_prcc( ...
    ones(20,3),(1:20).');

assert(all(isnan(R),'all'));

assert(strcmp(M.status,'no-active-inputs'));

fprintf('No active input detection: PASS\n');

%% FP32 inputs

R = mc_sensitivity_prcc( ...
    single([x,z]),single(2*x+z));

assert(isa(R,'double'));

assert(max(abs(R-1))<=tol);

fprintf('FP32 input / FP64 statistics: PASS\n');

%% Sample count mismatch

rejected = false;

try

    mc_sensitivity_prcc(ones(5,1),ones(4,1));

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:SampleCountMismatch');

end

assert(rejected);

fprintf('Sample count mismatch rejection: PASS\n');

%% Invalid input

rejected = false;

try

    mc_sensitivity_prcc([1;NaN],[1;2]);

catch

    rejected = true;

end

assert(rejected);

fprintf('Nonfinite input rejection: PASS\n');

fprintf('\nALL PRCC SENSITIVITY TESTS PASSED\n');

end
