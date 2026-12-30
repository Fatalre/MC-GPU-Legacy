function test_mc_sensitivity_pearson_v120

fprintf('\n========== PEARSON SENSITIVITY ==========\n');

tol = 1e-12;

%% Analytical relationships

x = (-5:5).';

z = x.^2-mean(x.^2);

P = [x,z];

Y = [2*x+3,-x,x.^2,x+z];

[R,M] = mc_sensitivity_pearson(P,Y);

expected = [
    1 -1 0
    0  0 1
];

err = max(abs(R(:,1:3)-expected),[],'all');

assert(err<=tol);

expectedMixed = [
    norm(x)/hypot(norm(x),norm(z))
    norm(z)/hypot(norm(x),norm(z))
];

assert(max(abs(R(:,4)-expectedMixed))<=tol);

assert(isequal(size(R),[2 4]));

disp(R);

fprintf('Analytical correlation: PASS\n');

%% Independent MATLAB reference

before = rng;

stream = RandStream('mt19937ar','Seed',42001);

P = randn(stream,10000,5);

Y = [
    2*P(:,1)-P(:,2), ...
    P(:,3).^2, ...
    P(:,4)+P(:,5)
];

[R,M] = mc_sensitivity_pearson(P,Y);

C = corrcoef([P,Y]);

reference = C(1:5,6:8);

err = max(abs(R-reference),[],'all');

fprintf('MATLAB reference difference: %.12e\n',err);

assert(err<=tol);

assert(isequal(before,rng));

fprintf('MATLAB reference verification: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Constant inputs and outputs

P = [x,ones(size(x)),z];

Y = [x,ones(size(x)),z];

[R,M] = mc_sensitivity_pearson(P,Y);

assert(all(isnan(R(2,:))));
assert(all(isnan(R(:,2))));

assert(M.undefinedInputs(2));
assert(M.undefinedOutputs(2));

assert(abs(R(1,1)-1)<=tol);
assert(abs(R(3,3)-1)<=tol);

fprintf('Degenerate columns: PASS\n');

%% Extreme numerical scales

P = [x*1e200,z*1e-200];

Y = [x*1e-200,-z*1e200];

R = mc_sensitivity_pearson(P,Y);

expected = [1 0;0 -1];

assert(max(abs(R-expected),[],'all')<=tol);

fprintf('Extreme numerical scaling: PASS\n');

%% FP32 input, FP64 statistics

[R,M] = mc_sensitivity_pearson( ...
    single(x),single(2*x));

assert(abs(R-1)<=tol);

assert(isa(R,'double'));

fprintf('FP32 input / FP64 statistics: PASS\n');

%% Sample count validation

rejected = false;

try

    mc_sensitivity_pearson(ones(10,2),ones(9,1));

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:SampleCountMismatch');

end

assert(rejected);

fprintf('Sample count mismatch rejection: PASS\n');

%% Nonfinite input validation

rejected = false;

try

    mc_sensitivity_pearson([1;NaN],[2;3]);

catch

    rejected = true;

end

assert(rejected);

fprintf('Nonfinite input rejection: PASS\n');

%% Insufficient samples

rejected = false;

try

    mc_sensitivity_pearson(1,2);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InsufficientSamples');

end

assert(rejected);

fprintf('Insufficient sample rejection: PASS\n');

disp('ALL PEARSON SENSITIVITY TESTS PASSED');

end
