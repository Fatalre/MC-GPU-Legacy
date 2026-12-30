function test_mc_sample_sobol_v110

fprintf('\n========== SOBOL QMC SAMPLER v1.1 ==========\n');

N = 16384;

seed = 42;

spec = [
    struct('name','Uniform', ...
        'distribution','uniform', ...
        'lower',2,'upper',8,'parameters',[])

    struct('name','Normal', ...
        'distribution','normal', ...
        'lower',-Inf,'upper',Inf,'parameters',[10 2])

    struct('name','TruncatedNormal', ...
        'distribution','normal', ...
        'lower',-1,'upper',1,'parameters',[0 1])

    struct('name','Triangular', ...
        'distribution','triangular', ...
        'lower',0,'upper',10,'parameters',2)

    struct('name','Lognormal', ...
        'distribution','lognormal', ...
        'lower',0,'upper',Inf,'parameters',[0 0.5])

    struct('name','TruncatedLognormal', ...
        'distribution','lognormal', ...
        'lower',0.5,'upper',2,'parameters',[0 0.5])
];

fprintf('Sample size: %d\n',N);
fprintf('Dimensions: %d\n',numel(spec));

%% Reproducibility and RNG isolation

before = rng;

[P,M,U] = mc_sample_sobol(spec,N,seed);

after = rng;

assert(isequal(before,after));

[P2,~,U2] = mc_sample_sobol(spec,N,seed);

assert(isequal(P,P2));
assert(isequal(U,U2));

[P3,~,U3] = mc_sample_sobol(spec,N,seed+1);

assert(~isequal(P,P3));
assert(~isequal(U,U3));

fprintf('Fixed-seed reproducibility: PASS\n');
fprintf('Different scramble seeds: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Nested sample sizes

for n = [256 1024 4096 8192]

    [Ps,~,Us] = mc_sample_sobol(spec,n,seed);

    assert(isequal(Us,U(1:n,:)));
    assert(isequal(Ps,P(1:n,:)));

end

fprintf('Nested sample prefixes: PASS\n');

%% Dyadic marginal stratification

expected = (0:N-1).';

for j = 1:size(U,2)

    strata = floor(U(:,j)*N);

    assert(isequal(sort(strata),expected));

end

fprintf('Dyadic marginal stratification: PASS\n');

%% Bounds

assert(all(isfinite(P),'all'));
assert(all(U>0 & U<1,'all'));

for j = 1:numel(spec)

    assert(all(P(:,j)>=spec(j).lower));

    assert(all(P(:,j)<=spec(j).upper));

end

fprintf('Physical bounds: PASS\n');

%% Analytical marginal means

expectedMeans = [
    5
    10
    0
    4
    exp(0.125)
];

observed = mean(P(:,1:5),1).';

error = abs(observed-expectedMeans);

tolerance = [
    0.001
    0.01
    0.001
    0.001
    0.01
];

assert(all(error<=tolerance));

results = table( ...
    string({spec(1:5).name}).', ...
    expectedMeans,observed,error,tolerance, ...
    'VariableNames',{ ...
    'Distribution','ExpectedMean', ...
    'SampleMean','AbsoluteError','Tolerance'});

disp(results);

fprintf('Analytical mean checks: PASS\n');

%% Gaussian copula correlation

normalSpec = repmat(spec(2),2,1);

R = [1 0.7;0.7 1];

X = mc_sample_sobol(normalSpec,N,seed,R);

C = corrcoef(X);

fprintf('Target correlation: %.6f\n',R(1,2));

fprintf('Observed correlation: %.6f\n',C(1,2));

assert(abs(C(1,2)-R(1,2))<0.02);

fprintf('Gaussian copula: PASS\n');

%% Invalid sample size

rejected = false;

try

    mc_sample_sobol(spec,1000,seed);

catch

    rejected = true;

end

assert(rejected);

fprintf('Invalid sample size rejection: PASS\n');

%% Invalid correlation and RNG recovery

before = rng;

rejected = false;

try

    mc_sample_sobol(normalSpec,1024,seed,[1 2;2 1]);

catch

    rejected = true;

end

assert(rejected);

assert(isequal(before,rng));

fprintf('Invalid correlation rejection: PASS\n');
fprintf('RNG recovery after error: PASS\n');

%% Metadata

assert(M.prefixStable);
assert(M.randomized);
assert(M.skip==0);
assert(M.leap==0);

disp(M.method);
disp(M.scramble);

fprintf('\nALL SOBOL QMC SAMPLER TESTS PASSED\n');

end
