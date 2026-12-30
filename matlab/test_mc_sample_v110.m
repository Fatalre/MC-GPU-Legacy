function test_mc_sample_v110

fprintf('\n========== MC SAMPLER v1.1 ==========\n');

N = 50000;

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

%% Reproducibility and global RNG isolation

before = rng;

[P,M,U] = mc_sample(spec,N,seed);

after = rng;

assert(isequal(before,after));

P2 = mc_sample(spec,N,seed);

assert(isequal(P,P2));

P3 = mc_sample(spec,N,seed+1);

assert(~isequal(P,P3));

fprintf('Reproducibility: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Nested sample sizes

Psmall = mc_sample(spec,1000,seed);

assert(isequal(Psmall,P(1:1000,:)));

fprintf('Nested sample prefix: PASS\n');

%% Bounds

for j = 1:numel(spec)

    assert(all(P(:,j)>=spec(j).lower));

    assert(all(P(:,j)<=spec(j).upper));

end

fprintf('Physical bounds: PASS\n');

%% Analytical marginal means

expected = [
    5
    10
    0
    4
    exp(0.125)
];

observed = mean(P(:,1:5),1).';

sem = std(P(:,1:5),0,1).'/sqrt(N);

error = abs(observed-expected);

assert(all(error<=5*sem));

T = table( ...
    string({spec(1:5).name}).', ...
    expected,observed,error,sem, ...
    'VariableNames', ...
    {'Distribution','ExpectedMean', ...
    'SampleMean','AbsoluteError','SEM'});

disp(T);

fprintf('Analytical mean checks: PASS\n');

%% Gaussian correlation

normalSpec = repmat(spec(2),2,1);

R = [1 0.7;0.7 1];

X = mc_sample(normalSpec,N,seed,R);

C = corrcoef(X);

fprintf('Target latent correlation: %.6f\n',R(1,2));

fprintf('Observed correlation: %.6f\n',C(1,2));

assert(abs(C(1,2)-R(1,2))<0.02);

fprintf('Gaussian copula: PASS\n');

%% Invalid correlation matrix rejection

rejected = false;

try

    mc_sample(normalSpec,100,seed,[1 2;2 1]);

catch

    rejected = true;

end

assert(rejected);

fprintf('Invalid correlation rejection: PASS\n');

disp(M.method);
disp(M.generator);

assert(all(U>0 & U<1,'all'));

fprintf('\nALL MC SAMPLER TESTS PASSED\n');

end
