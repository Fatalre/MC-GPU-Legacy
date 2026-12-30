function test_mc_sample_lhs_v110

fprintf('\n========== LHS SAMPLER v1.1 ==========\n');

N = 10000;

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

%% Reproducibility

before = rng;

[P,M,U] = mc_sample_lhs(spec,N,seed);

after = rng;

assert(isequal(before,after));

[P2,~,U2] = mc_sample_lhs(spec,N,seed);

assert(isequal(P,P2));
assert(isequal(U,U2));

[P3,~,U3] = mc_sample_lhs(spec,N,seed+1);

assert(~isequal(P,P3));
assert(~isequal(U,U3));

fprintf('Reproducibility: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Exact Latin hypercube stratification

expected = (0:N-1).';

for j = 1:size(U,2)

    strata = floor(U(:,j)*N);

    assert(isequal(sort(strata),expected));

end

fprintf('Exact Latin hypercube stratification: PASS\n');

%% Bounds

assert(all(isfinite(P),'all'));

for j = 1:numel(spec)

    assert(all(P(:,j)>=spec(j).lower));

    assert(all(P(:,j)<=spec(j).upper));

end

fprintf('Physical bounds: PASS\n');

%% Analytical means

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

T = table( ...
    string({spec(1:5).name}).', ...
    expectedMeans,observed,error,tolerance, ...
    'VariableNames',{ ...
    'Distribution','ExpectedMean', ...
    'SampleMean','AbsoluteError','Tolerance'});

disp(T);

fprintf('Analytical mean checks: PASS\n');

%% Correlated Latin hypercube

normalSpec = repmat(spec(2),2,1);

R = [1 0.7;0.7 1];

[X,metaCorr,Ucorr] = ...
    mc_sample_lhs(normalSpec,N,seed,R);

C = corrcoef(X);

fprintf('Target correlation: %.6f\n',R(1,2));

fprintf('Observed correlation: %.6f\n',C(1,2));

assert(abs(C(1,2)-R(1,2))<0.03);

for j = 1:size(Ucorr,2)

    assert(isequal( ...
        sort(floor(Ucorr(:,j)*N)),expected));

end

assert(~metaCorr.physicalMarginalStratificationGuaranteed);

fprintf('Gaussian copula: PASS\n');

%% Invalid correlation

rejected = false;

try

    mc_sample_lhs(normalSpec,100,seed,[1 2;2 1]);

catch

    rejected = true;

end

assert(rejected);

fprintf('Invalid correlation rejection: PASS\n');

%% Metadata

assert(~M.prefixStable);
assert(M.randomized);
assert(M.physicalMarginalStratificationGuaranteed);

assert(all(U>0 & U<1,'all'));

fprintf('Metadata verification: PASS\n');

fprintf('\nALL LHS SAMPLER TESTS PASSED\n');

end
