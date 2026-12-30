function test_mc_sensitivity_spearman_v120

fprintf('\n========== SPEARMAN SENSITIVITY ==========\n');

tol = 1e-12;

%% Analytical monotonic relationships

x = (-5:5).';

P = x;

Y = [
    x
];

Y = [
    x, ...
    x.^3, ...
    exp(x), ...
    -exp(x), ...
    x.^2
];

[R,M] = mc_sensitivity_spearman(P,Y);

expected = [1 1 1 -1 0];

assert(max(abs(R-expected))<=tol);

disp(R);

fprintf('Analytical monotonic relationships: PASS\n');

%% Verification of average ranks

A = [
    3
    1
    1
    2
    3
];

[ranks,ties] = mc_rank_columns(A);

expectedRanks = [
    4.5
    1.5
    1.5
    3
    4.5
];

assert(isequal(ranks,expectedRanks));
assert(ties==2);

fprintf('Average tie ranks: PASS\n');

%% Analytical tied observations

P = [1;1;2;3];

Y = [1;2;2;3];

[R,M] = mc_sensitivity_spearman(P,Y);

assert(abs(R-5/6)<=tol);

assert(M.inputTieCounts==1);
assert(M.outputTieCounts==1);

fprintf('Analytical tied correlation: PASS\n');

%% Independent MATLAB reference

before = rng;

stream = RandStream('mt19937ar','Seed',42002);

P = randn(stream,10000,5);

% Deliberately introduce ties.

P(:,2) = round(P(:,2));

Y = [
    P(:,1).^3, ...
    round(P(:,2)+P(:,3)), ...
    exp(P(:,4))-P(:,5)
];

[R,M] = mc_sensitivity_spearman(P,Y);

reference = corr(P,Y,'Type','Spearman');

err = max(abs(R-reference),[],'all');

fprintf('MATLAB reference difference: %.12e\n',err);

assert(err<=tol);

assert(isequal(before,rng));

fprintf('MATLAB reference verification: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Independent rank reference

[ranks,~] = mc_rank_columns(P);

rankReference = tiedrank(P);

assert(isequal(ranks,rankReference));

fprintf('MATLAB tiedrank verification: PASS\n');

%% Monotonic transformation invariance

R1 = mc_sensitivity_spearman(P,Y);

P2 = P;

P2(:,1) = exp(P(:,1));

P2(:,3) = P(:,3).^3;

R2 = mc_sensitivity_spearman(P2,Y);

assert(max(abs(R1-R2),[],'all')<=tol);

fprintf('Monotonic transformation invariance: PASS\n');

%% Constant inputs and outputs

P = [x,ones(size(x))];

Y = [x.^3,ones(size(x))];

[R,M] = mc_sensitivity_spearman(P,Y);

assert(abs(R(1,1)-1)<=tol);

assert(all(isnan(R(2,:))));
assert(all(isnan(R(:,2))));

assert(M.undefinedInputs(2));
assert(M.undefinedOutputs(2));

assert(M.inputTieCounts(2)==numel(x)-1);

fprintf('Degenerate columns: PASS\n');

%% FP32 input

R = mc_sensitivity_spearman( ...
    single(x),single(x.^3));

assert(isa(R,'double'));
assert(abs(R-1)<=tol);

fprintf('FP32 input / FP64 statistics: PASS\n');

%% Sample count mismatch

rejected = false;

try

    mc_sensitivity_spearman(ones(5,1),ones(4,1));

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:SampleCountMismatch');

end

assert(rejected);

fprintf('Sample count mismatch rejection: PASS\n');

%% Nonfinite values

rejected = false;

try

    mc_sensitivity_spearman([1;Inf],[2;3]);

catch

    rejected = true;

end

assert(rejected);

fprintf('Nonfinite input rejection: PASS\n');

%% Insufficient observations

rejected = false;

try

    mc_sensitivity_spearman(1,2);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InsufficientSamples');

end

assert(rejected);

fprintf('Insufficient sample rejection: PASS\n');

fprintf('\nALL SPEARMAN SENSITIVITY TESTS PASSED\n');

end
